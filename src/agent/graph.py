"""LangGraph workflow: prepare -> route -> retrieve -> assess -> generate -> verify."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from src import prompts
from src.agent import coverage, ranking, requirements, routing, tables
from src.agent import evidence as checks
from src.agent.state import AgentState
from src.agent.tools import (
    EXTERNAL_TOOLS,
    ToolCall,
    build_tools,
    run_tool,
    to_evidence,
    validate_call,
)
from src.models.provider import LLMProvider, ModelReply, ProviderError
from src.models.schemas import Answer, Citation, DraftAnswer, Evidence, Verdicts
from src.quota import QuotaExceeded
from src.retrieval.index import Corpus
from src.retrieval.query import split_question


class ResearchAgent:
    """One agent per request context. ``charge`` enforces quotas before each model call."""

    def __init__(self, corpus: Corpus, provider: LLMProvider | None,
                 charge: Callable[[], None] = lambda: None,
                 clock: Callable[[], float] = time.monotonic,
                 no_model_reason: str = "No model API key is configured.") -> None:
        self.corpus, self.provider, self.charge, self.clock = corpus, provider, charge, clock
        self.no_model_reason = no_model_reason
        self.settings = corpus.settings
        self.graph = self._build()

    def _build(self):
        graph = StateGraph(AgentState)
        for name in ("prepare", "route", "retrieve", "assess", "rewrite", "generate", "verify",
                     "fill", "finish"):
            graph.add_node(name, getattr(self, f"_{name}"))
        graph.add_edge(START, "prepare")
        graph.add_conditional_edges("prepare", self._unless_done("route"), ["route", END])
        graph.add_conditional_edges("route", self._unless_done("retrieve"), ["retrieve", END])
        graph.add_conditional_edges("retrieve", self._unless_done("assess"), ["assess", END])
        graph.add_conditional_edges("assess", self._after_assess,
                                    ["rewrite", "generate", "finish", END])
        graph.add_edge("rewrite", "retrieve")
        graph.add_conditional_edges("generate", self._unless_done("verify"), ["verify", END])
        graph.add_conditional_edges("verify", self._after_verify, ["fill", "finish"])
        graph.add_conditional_edges("fill", self._after_fill, ["verify", "finish"])
        graph.add_edge("finish", END)
        return graph.compile()

    def run(self, question: str, selected_ids: list[str], history: list[dict] | None = None,
            task: str | None = None, records: list[Evidence] | None = None,
            on_event: Callable[[list[dict]], None] | None = None) -> AgentState:
        """Run one request to completion and return the final state.

        ``on_event`` receives the recorded workflow events after each step, for live progress."""
        state: AgentState = {
            "question": question, "selected_ids": list(selected_ids), "task": task,
            "history": (history or [])[-2 * self.settings.history_turns:],
            "records": records or [], "tool_calls": [], "tools_run": [], "hits": [],
            "evidence": [], "missing": {}, "proposal": {}, "retries": 0, "model_calls": 0,
            "tokens": 0, "started": self.clock(), "errors": [], "events": [], "draft": None,
            "claims": [], "pending": [], "answer": None, "filled": False, "notes": [],
        }
        config = {"recursion_limit": self.settings.recursion_limit}
        try:
            if on_event is None:
                return self.graph.invoke(state, config)
            latest = state
            for latest in self.graph.stream(state, config, stream_mode="values"):
                on_event(latest["events"])
            return latest
        except GraphRecursionError:
            state["answer"] = Answer(outcome="error", message="The workflow step limit was hit.")
            return state

    # Helpers

    def _event(self, state: AgentState, step: str, detail: str) -> list[dict]:
        elapsed = round(self.clock() - state["started"], 2)
        return state["events"] + [{"step": step, "detail": detail, "elapsed_s": elapsed}]

    def _remaining(self, state: AgentState) -> float:
        return self.settings.max_elapsed_s - (self.clock() - state["started"])

    def _model_blocker(self, state: AgentState) -> str:
        cfg = self.settings
        if self.provider is None:
            return self.no_model_reason
        if state["model_calls"] >= cfg.max_model_calls:
            return "The model-call limit for this request was reached."
        if state["tokens"] >= cfg.request_token_budget:
            return "The token budget for this request was reached."
        if self._remaining(state) <= 2:
            return "The time budget for this request was reached."
        return ""

    def _call_model(self, state: AgentState, call: Callable[[float], ModelReply]) -> ModelReply:
        """Charge quota and count the call, whether or not it succeeds."""
        self.charge()
        state["model_calls"] += 1
        reply = call(min(30.0, self._remaining(state)))
        state["tokens"] += reply.tokens
        return reply

    @staticmethod
    def _unless_done(next_node: str):
        return lambda state: END if state.get("answer") else next_node

    # Nodes

    def _prepare(self, state: AgentState) -> dict:
        question = state["question"].strip()
        selected = [d for d in state["selected_ids"] if d in self.corpus.documents]
        selected += [r.doc_id for r in state["records"]]
        problem = ""
        if not question:
            problem = "Enter a question."
        elif len(question) > self.settings.max_question_chars:
            problem = f"Questions are limited to {self.settings.max_question_chars} characters."
        elif not selected:
            problem = "Select at least one paper first."
        if problem:
            return {"answer": Answer(outcome="error", message=problem)}
        history = state["history"]
        query = routing.resolve_follow_up(question, history)
        referred, unclear = routing.resolve_reference(
            question, history, selected, self.corpus.documents)
        if unclear:
            return {"answer": Answer(outcome="clarify", message=unclear)}
        selected = referred or routing.focus_documents(query, self.corpus.documents, selected)
        records = [r for r in state["records"] if r.doc_id in selected]
        detail = f"{len(selected)} source(s) selected"
        if query != question:
            detail += "; follow-up resolved with the previous question"
        return {"selected_ids": selected, "query": query, "records": records,
                "history": ([h for h in history if h["role"] == "user"][-1:]
                            if query != question else []),
                "events": self._event(state, "Prepare", detail)}

    def _route(self, state: AgentState) -> dict:
        selected = state["selected_ids"]  # uploaded papers and chosen discovery records
        task = state["task"] or routing.direct_route(state["question"], len(selected))
        if (task is None and len(selected) == 2 and ranking.is_ranking_question(state["question"])
                and not re.search(r"review|summari[sz]e|search|find|gaps?",
                                  state["question"], re.I)):
            task = "compare_papers"
        short_follow_up = (state["query"] != state["question"]
                           and len(checks.content_terms(state["question"])) < 3)
        if not state["task"] and short_follow_up:
            task = None  # what "and the other one?" asks for depends on the conversation
        # Recognise factual questions even when the paper name comes first.
        question = state["question"]
        discovery = routing.wants_external(question)
        if not discovery and task in EXTERNAL_TOOLS:
            task = "search_documents"
        if task is None and not discovery:
            parts = re.split(r"[,;:]\s+", question, maxsplit=1)
            if (len(parts) == 2 and re.match(r"(?i)^(in|according to|based on|from)\b", parts[0])
                    and routing.direct_route(parts[1], len(selected)) == "search_documents"):
                task = "search_documents"
        how = "shortcut" if state["task"] else "rule"
        calls: list[ToolCall] = []
        errors = list(state["errors"])
        if task is None and not self._model_blocker(state):
            how = "model"
            try:
                tools = build_tools(self.corpus, selected)
                if not discovery:
                    tools = [tool for tool in tools if tool.name not in EXTERNAL_TOOLS]
                reply = self._call_model(state, lambda t: self.provider.select_tools(
                    prompts.ROUTER, self._router_input(state),
                    tools, t))
                for raw in reply.tool_calls[: self.settings.max_tool_calls]:
                    try:
                        if not discovery and raw["name"] in EXTERNAL_TOOLS:
                            continue
                        calls.append(validate_call(raw["name"], raw["args"], selected))
                    except (ValueError, KeyError) as exc:
                        errors.append(f"Rejected tool call: {exc}")
            except (ProviderError, QuotaExceeded) as exc:
                errors.append(str(exc))
        if not calls:
            name = task or "search_documents"
            if how == "model":
                how = "fallback"
            if name == "compare_papers" and len(selected) < 2:
                return {"answer": Answer(outcome="error",
                                         message="Comparison needs two or more papers."),
                        "errors": errors}
            args = _default_args(name, state)
            try:
                calls = [validate_call(name, args, selected)]
            except ValueError as exc:
                return {"answer": Answer(outcome="error", message=str(exc)), "errors": errors}
        names = ", ".join(c.name for c in calls)
        return {"tool_calls": calls, "errors": errors, "model_calls": state["model_calls"],
                "tokens": state["tokens"],
                "events": self._event(state, "Route", f"{names} (chosen by {how})")}

    def _router_input(self, state: AgentState) -> str:
        docs = {d: self.corpus.documents[d].label[:100]
                for d in state["selected_ids"] if d in self.corpus.documents}
        docs |= {r.doc_id: f"{r.source[:100]} ({r.level})" for r in state["records"]}
        recent = [h["content"][:200] for h in state["history"] if h["role"] == "user"][-2:]
        return json.dumps({"documents": docs, "recent_questions": recent,
                           "request": state["question"]})

    def _retrieve(self, state: AgentState) -> dict:
        selected = [d for d in state["selected_ids"] if d in self.corpus.documents]
        hits, missing, proposal = [], {}, {}
        events = state["events"]
        for call in state["tool_calls"]:
            if state["retries"] and call.name in ("search_documents", "inspect_evidence"):
                call = ToolCall(call.name, {**call.args, "query": state["query"]})
            result = run_tool(call, self.corpus, selected)
            hits += result.hits
            proposal = result.proposal or proposal
            for doc_id, labels in result.missing.items():
                missing[doc_id] = sorted(set(missing.get(doc_id, [])) | set(labels))
            found = len({h.chunk.doc_id for h in result.hits})
            events = self._event({**state, "events": events}, f"Tool: {call.name}",
                                 f"{len(result.hits)} passage(s) from {found} document(s)")
        if proposal and all(c.name in EXTERNAL_TOOLS for c in state["tool_calls"]):
            answer = Answer(outcome="external_proposal", proposal=proposal,
                            message="Nothing has been sent yet. Review the query in Discover.")
            return {"answer": answer, "proposal": proposal, "events": events}
        if len(split_question(state["query"])) > 1 and any(
                c.name in ("search_documents", "inspect_evidence") for c in state["tool_calls"]):
            # A model-written tool query may drop a clause, so search the user's own words too.
            hits = self.corpus.search(state["query"], selected) + hits
        if state["retries"]:  # keep what the first attempt found as well
            hits = hits + state["hits"]
        budget = self.settings.context_token_budget
        items = to_evidence(hits, self.corpus, budget, state["records"])
        return {"hits": hits, "evidence": items, "missing": missing, "proposal": proposal,
                "tools_run": state["tools_run"] + [c.name for c in state["tool_calls"]],
                "events": events}

    def _assess(self, state: AgentState) -> dict:
        texts = [f"{e.context} {e.text}" for e in state["evidence"]]
        score = routing.coverage(state["query"], texts)
        searching = any(c.name in ("search_documents", "inspect_evidence")
                        for c in state["tool_calls"])
        covered = {e.doc_id for e in state["evidence"]}
        absent = [d for d in state["selected_ids"] if d not in covered]
        detail = (
            f"query-term coverage {score:.0%}" if searching
            else f"{len(covered)} source(s) retrieved"
        )
        if absent:
            detail += f"; {len(absent)} source(s) without evidence"
        return {"coverage": score, "events": self._event(state, "Assess evidence", detail)}

    def _after_assess(self, state: AgentState) -> str:
        weak = not state["evidence"] or state["coverage"] < 0.5
        searching = any(c.name in ("search_documents", "inspect_evidence")
                        for c in state["tool_calls"])
        if weak and searching and state["retries"] < self.settings.max_retrieval_retries:
            return "rewrite"
        # Word overlap only proves irrelevance when there was no semantic ranking to go on.
        lexical = not any(h.similarity is not None for h in state["hits"])
        if not state["evidence"] or (searching and lexical and state["coverage"] < 0.2):
            return "finish"  # abstain without spending a model call
        return "generate"

    def _rewrite(self, state: AgentState) -> dict:
        query = routing.rewrite_query(state["query"])
        return {"query": query, "retries": state["retries"] + 1,
                "events": self._event(state, "Retry", "rewrote the query and retrieving again")}

    def _generate(self, state: AgentState) -> dict:
        passages = [checks.citation_from_passage(e) for e in state["evidence"]]
        single = len(split_question(state["question"])) == 1
        if single and set(state["tools_run"]) == {"search_documents"}:
            table_answer = tables.lookup(
                state["question"], self.corpus.documents, state["selected_ids"])
            if table_answer:
                events = self._event(state, "Table lookup", "Matched a table row and column")
                return {"answer": table_answer, "events": events}
        blocker = self._model_blocker(state)
        if blocker:
            return {"answer": self._evidence_only(state, blocker, passages)}
        correction = ranking.metric_correction(state)
        if correction:
            events = self._event(state, "Check metrics", "Matched distinct test metrics locally")
            return {"answer": correction, "events": events}
        task = state["tool_calls"][0].name
        instructions = " ".join(prompts.TASKS.get(c.name, "") for c in state["tool_calls"])
        required = requirements.sections(state["question"], [c.name for c in state["tool_calls"]])
        if ranking.focused_ranking(state["question"], required):
            required = required[2:]
            instructions = "Check the premise and explain whether the scores support a ranking."
        parts = split_question(state["question"])
        payload = json.dumps({
            "requested_parts": parts if len(parts) > 1 else [],
            "required_heading": required,
            "task": instructions or prompts.TASKS["search_documents"],
            "question": state["question"],
            "previous_questions": [h["content"][:200] for h in state["history"]
                                   if h["role"] == "user"][-2:],
            "EVIDENCE": [{"id": e.eid, "source": e.source, "page": e.page, "level": e.level,
                          "text": f"{e.context}\n{e.text}".strip()} for e in state["evidence"]],
        }, ensure_ascii=False)
        errors = list(state["errors"])
        draft, note = None, ""
        for attempt in (1, 2):  # one repair attempt for malformed output
            if self._model_blocker(state):
                break
            try:
                reply = self._call_model(state, lambda t, user=payload + note: (
                    self.provider.complete_json(
                        prompts.SYSTEM + prompts.SCIENTIFIC_RULES, user,
                        self.settings.max_output_tokens, t)))
                candidate = DraftAnswer.model_validate_json(_strip_fences(reply.text))
                missing = requirements.missing(required, candidate.claims)
                weak = requirements.quality(required, candidate.claims)
                weak += self._study_gaps(state, required, candidate.claims)
                if draft is None or (
                    len(missing) < len(requirements.missing(required, draft.claims))
                ):
                    draft = candidate
                if (missing or weak) and attempt == 1:
                    note = ("\nYour previous reply had these problems: "
                            + "; ".join([f"missing heading {m}" for m in missing] + weak)
                            + ". Regenerate the complete answer with every required heading "
                            "and cite every selected study.")
                    continue
                break
            except ValidationError:
                errors.append(f"Model output failed validation (attempt {attempt}).")
                note = "\nYour previous reply was not valid JSON for the schema. Be brief."
            except (ProviderError, QuotaExceeded) as exc:
                errors.append(str(exc))
                if isinstance(exc, ProviderError) and exc.kind == "format" and attempt == 1:
                    note = "\nKeep the JSON short."
                    continue
                break
        counts = {"model_calls": state["model_calls"], "tokens": state["tokens"], "errors": errors}
        if draft is None:
            reason = errors[-1] if errors else "No model output."
            return {**counts, "answer": self._evidence_only(state, reason, passages),
                    "events": self._event(state, "Generate", "no usable model output")}
        return {**counts, "draft": draft,
                "events": self._event(state, "Generate", f"{task}: {len(draft.claims)} claim(s)")}

    def _evidence_only(self, state: AgentState, reason: str, passages: list[Citation]) -> Answer:
        hints = []
        parts = split_question(state["question"])
        for need in coverage.needs_for(parts, self.corpus.documents) if len(parts) > 1 else []:
            hints.append(self._pointer(state, need))
        return Answer(
            outcome="evidence_only", passages=passages, proposal=state["proposal"],
            caveats=self._coverage_notes(state) + hints,
            diagnosis="No answer was generated: " + reason,
            message=f"{reason} Showing retrieved passages without a generated answer.",
        )

    def _study_gaps(self, state: AgentState, required, claims) -> list[str]:
        """Comparison problems, worded for the model (study labels, not internal ids)."""
        found = requirements.uncovered_studies(
            required, claims, state["evidence"], state["selected_ids"])
        docs = self.corpus.documents
        return [
            "Comparability must cite both studies" if item == "Comparability" else
            f"no claim cites {docs[item].label if item in docs else item}"
            for item in found]

    def _verify(self, state: AgentState) -> dict:
        by_id = {e.eid: e for e in state["evidence"]}
        allowed = set(state["selected_ids"])
        claims, pending = list(state["claims"]), []
        seen = {(c.heading, checks.normalize(c.text)) for c in claims}
        for draft in state["draft"].claims:
            key = (draft.heading, checks.normalize(draft.text))
            if key in seen:
                continue
            seen.add(key)
            claim, needs_check = checks.verify_claim(draft, by_id, allowed)
            if needs_check:
                pending.append(len(claims))
            claims.append(claim)
        errors = list(state["errors"])
        if pending and not self._model_blocker(state):
            items = [{"index": i, "claim": claims[i].text,
                      "passage": "\n".join(
                          c.passage for c in sorted(claims[i].citations, key=lambda c: not c.quote)
                      )[:2400]}
                     for i in pending[:8]]
            try:
                reply = self._call_model(state, lambda t: self.provider.complete_json(
                    prompts.VERIFIER + prompts.SCIENTIFIC_RULES,
                    json.dumps(items, ensure_ascii=False), 900, t))
                verdicts = Verdicts.model_validate_json(_strip_fences(reply.text))
                for verdict in verdicts.verdicts:
                    if verdict.index in pending[:8]:
                        checks.apply_verdict(claims[verdict.index], verdict.verdict)
            except ValidationError:
                errors.append("The support check returned invalid output.")
            except (ProviderError, QuotaExceeded) as exc:
                errors.append(str(exc))
        ok = sum(c.status != "insufficient" for c in claims)
        return {"claims": claims, "errors": errors, "model_calls": state["model_calls"],
                "tokens": state["tokens"],
                "events": self._event(state, "Verify citations",
                                      f"{ok} kept, {len(claims) - ok} suppressed")}

    def _needs(self, state: AgentState) -> list[coverage.Need]:
        """Facts to track: only for plain questions with more than one part."""
        parts = split_question(state["question"])
        plain = all(t in ("search_documents", "inspect_evidence") for t in state["tools_run"])
        if not plain or (len(parts) == 1 and not _SCOPED.search(state["question"])):
            return []
        return coverage.needs_for(parts, self.corpus.documents)

    def _after_verify(self, state: AgentState) -> str:
        missing = coverage.unaddressed(self._needs(state), state["claims"])
        if missing and not state["filled"] and not self._model_blocker(state):
            return "fill"
        return "finish"

    def _fill(self, state: AgentState) -> dict:
        """One targeted second attempt for the parts that are still unanswered."""
        missing = coverage.unaddressed(self._needs(state), state["claims"])
        selected = [d for d in state["selected_ids"] if d in self.corpus.documents]
        hits = [h for need in missing for h in self.corpus.search(need.text, selected, 3)]
        items = to_evidence(hits, self.corpus, self.settings.context_token_budget // 2)
        known = {e.chunk_id: e for e in state["evidence"] if not e.shortened}
        evidence = list(state["evidence"])
        offered = []
        for item in items:
            if item.chunk_id not in known:
                item = item.model_copy(update={"eid": f"E{len(evidence) + 1}"})
                evidence.append(item)
                known[item.chunk_id] = item
            offered.append(known[item.chunk_id])
        payload = json.dumps({
            "question": " ".join(f"{n.text}?" for n in missing),
            "task": "Answer only these unanswered parts, one claim each. Leave out any part the "
                    "evidence does not state.",
            "EVIDENCE": [{"id": e.eid, "source": e.source, "page": e.page, "level": e.level,
                          "text": f"{e.context}\n{e.text}".strip()} for e in offered],
        }, ensure_ascii=False)
        errors, draft = list(state["errors"]), DraftAnswer()
        try:
            reply = self._call_model(state, lambda t: self.provider.complete_json(
                prompts.SYSTEM + prompts.SCIENTIFIC_RULES, payload,
                self.settings.max_output_tokens, t))
            draft = DraftAnswer.model_validate_json(_strip_fences(reply.text))
        except ValidationError:
            errors.append("The follow-up attempt returned invalid output.")
        except (ProviderError, QuotaExceeded) as exc:
            errors.append(str(exc))
        previous = state["draft"]
        merged = previous.model_copy(update={
            "claims": draft.claims, "conflicts": previous.conflicts + draft.conflicts})
        return {"draft": merged, "evidence": evidence, "filled": True, "errors": errors,
                "model_calls": state["model_calls"], "tokens": state["tokens"],
                "events": self._event(state, "Fill gaps",
                                      f"retried {len(missing)} unanswered part(s)")}

    def _after_fill(self, state: AgentState) -> str:
        return "verify" if state["draft"].claims else "finish"

    def _pointer(self, state: AgentState, need: coverage.Need) -> str:
        """Say what is missing and quote the closest retrieved sentence, clearly labelled."""
        note = f'Not answered: "{need.text}".'
        documents = [self.corpus.documents[d] for d in state["selected_ids"]
                     if d in self.corpus.documents]
        if absent := coverage.absent_scope(need, documents):
            return f'{note} The selected papers never use the word "{absent[0]}".'
        if found := coverage.closest_sentence(need, state["evidence"]):
            sentence, item = found
            where = f"page {item.page}" if item.page else item.level
            note += (f' Closest retrieved sentence, not verified as the answer '
                     f'({item.eid}, {where}): "{sentence}"')
        return note

    def _coverage_notes(self, state: AgentState) -> list[str]:
        notes = []
        for doc_id, labels in state["missing"].items():
            document = self.corpus.documents.get(doc_id)
            if document:
                notes.append(f"No dedicated passage matched these topics for {document.label}: "
                             f"{', '.join(labels)}.")
        covered = {e.doc_id for e in state["evidence"]}
        included = {e.chunk_id for e in state["evidence"]}
        dropped: dict[str, set[str]] = {}
        kept: dict[str, set[str]] = {}
        for hit in state["hits"]:
            target = kept if hit.chunk.chunk_id in included else dropped
            target.setdefault(hit.chunk.doc_id, set()).update(hit.facets)
        for doc_id, labels in dropped.items():
            lost = labels - kept.get(doc_id, set())
            if lost and doc_id in self.corpus.documents:
                label = self.corpus.documents[doc_id].label
                notes.append(f"Left out of {label} to fit the context budget: "
                             f"{', '.join(sorted(lost))}.")
        if any(e.shortened for e in state["evidence"]):
            notes.append("Long passages were shortened to fit the context budget.")
        for doc_id in state["selected_ids"]:
            if (doc_id not in covered and doc_id in self.corpus.documents
                    and any(t not in ("search_documents", "inspect_evidence")
                            for t in state["tools_run"])):
                label = self.corpus.documents[doc_id].label
                notes.append(f"No passage from {label} was used for this request.")
        available = len(self.corpus.chunks(state["selected_ids"]))
        used = sum(bool(e.chunk_id) for e in state["evidence"])
        simple = ("search_documents", "inspect_evidence")
        if 0 < used < available and any(t not in simple for t in state["tools_run"]):
            notes.append(f"Based on {used} of {available} passages, not the full text.")
        return notes

    def _finish(self, state: AgentState) -> dict:
        if state.get("answer"):
            return {}
        notes = self._coverage_notes(state)
        draft = state.get("draft")
        gaps = coverage.unaddressed(self._needs(state), state["claims"])
        unresolved = [self._pointer(state, need) for need in gaps]
        passages = [checks.citation_from_passage(e) for e in state["evidence"]]
        if draft is None:
            answer = Answer(
                outcome="abstained", not_found=[state["question"]], caveats=notes + unresolved,
                passages=passages, message="Not found in retrieved evidence.",
                diagnosis="Retrieval found no passage that matches the question.",
            )
        else:
            kept = [c for c in state["claims"] if c.status != "insufficient"]
            suppressed = [c for c in state["claims"] if c.status == "insufficient"]
            weak = any(c.status == "partial" for c in kept)
            required = requirements.sections(state["question"], state["tools_run"])
            if ranking.focused_ranking(state["question"], required):
                required = required[2:]
            # Drop "not found" items that a kept claim went on to answer.
            listed = coverage.needs_for(draft.not_found, self.corpus.documents)
            still = {n.text for n in coverage.unaddressed(listed, kept)} if gaps else None
            not_found = [item[:200] for item in draft.not_found if still is None or item in still]
            by_id = {e.eid: e for e in state["evidence"]}
            conflicts = [c for d in draft.conflicts if (c := checks.check_conflict(d, by_id))]
            # The model's own notes are not verified: label them, and drop unseen numbers.
            model_notes = [f"Model note (not verified): {note[:300]}" for note in draft.caveats
                           if checks.numbers_are_grounded(note, state["evidence"])]
            incomplete = requirements.missing(required, kept)
            if incomplete:
                notes.append("Incomplete answer. Missing sections: " + ", ".join(incomplete))
            notes += requirements.quality(required, kept)
            notes += [f"Comparison gap: {gap}." for gap in
                      self._study_gaps(state, required, kept)]
            question = state["question"]
            if checks.ORDERING_TERMS.search(question) and len(checks.metric_families(question)) > 1:
                first, second = checks.metric_families(question)[:2]
                notes.append(f"{first} and {second} measure different things, so these values "
                             "alone cannot show that one model is better.")
            if not kept:
                outcome = "abstained"
            elif (suppressed or weak or not_found or state["missing"] or incomplete or unresolved
                  or any(c.kind == "conflict" for c in conflicts)):
                outcome = "partial"
            else:
                outcome = "answered"
            diagnosis = ""
            if outcome != "answered":
                if state["errors"]:
                    diagnosis = "A model request failed: " + state["errors"][-1]
                elif suppressed:
                    diagnosis = (f"{len(suppressed)} generated statement(s) failed verification "
                                 "against the cited passages.")
                elif unresolved or not_found:
                    diagnosis = "Some requested details were not found in the retrieved passages."
                elif weak:
                    diagnosis = "Some statements are only partly supported by their passages."
                elif not kept:
                    diagnosis = "The model produced no statement supported by the passages."
            answer = Answer(
                outcome=outcome, claims=kept, suppressed=suppressed, conflicts=conflicts,
                not_found=not_found, diagnosis=diagnosis,
                caveats=list(dict.fromkeys(model_notes + notes + unresolved)),
                proposal=state["proposal"], passages=passages,
                message="" if kept else "Not found in retrieved evidence.",
            )
        return {"answer": answer, "events": self._event(state, "Finish", answer.outcome)}


_SCOPED = re.compile(r"(?i)\b(trainable|non-trainable|learnable)\b")
def _default_args(name: str, state: AgentState) -> dict:
    if name in ("search_documents", "inspect_evidence"):
        return {"query": state["query"][:500]}
    if name == "search_academic_papers":
        return {"query": state["question"][:300]}
    if name == "lookup_doi":
        match = re.search(r"10\.\d{4,9}/\S+", state["question"])
        return {"doi": match.group().rstrip(".,;)") if match else ""}
    return {}


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    return text
