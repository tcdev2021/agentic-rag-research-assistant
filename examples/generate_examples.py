"""Regenerate the fictional teaching PDFs (requires reportlab, a development dependency).

Every study, number and finding below is invented for teaching. None is a publication.
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).parent
NOTICE = ("FICTIONAL TEACHING DOCUMENT. All data and findings are invented. Not a publication, "
          "not medical evidence, not a benchmark. Released under CC0 1.0. Fictional year 2025.")

PAPERS = {
    "fictional_cxr_patient_split.pdf": {
        "title": "Teaching Study A: Pneumonia Detection on Chest Radiographs with a Patient-Level "
                 "Split",
        "pages": [
            [("Abstract", "We describe an invented study of pneumonia detection on chest "
              "radiographs. A DenseNet-121 classifier reached a test AUC of 0.89 on a held-out "
              "set from the same hospital."),
             ("Introduction", "Delayed reading of chest radiographs motivates automated triage. "
              "The objective was to measure discrimination for pneumonia when no patient appears "
              "in more than one split."),
             ("Data and preprocessing", "This retrospective single-center dataset contains 4,200 "
              "radiographs from 3,100 patients. Images were split by patient into 70% training, "
              "10% validation and 20% test. Images were resized to 320 pixels and intensity "
              "normalized. Lateral views were excluded.")],
            [("Methods", "The model was a DenseNet-121 network initialised with ImageNet weights. "
              "Training used the Adam optimizer with a learning rate of 0.0001 for 30 epochs and "
              "binary cross-entropy loss. The baseline was logistic regression on image intensity "
              "histograms."),
             ("Results", "The DenseNet-121 achieved a test AUC of 0.89 with a 95% confidence "
              "interval of 0.86 to 0.92. Sensitivity was 0.82 and specificity was 0.80 at the "
              "validation-selected threshold."),
             "TABLE",
             ("Limitations", "No external validation was performed. Labels came from radiology "
              "reports and were not adjudicated. Performance in children was not evaluated."),
             ("Conclusion", "In this invented cohort the classifier separated pneumonia from "
              "normal studies on internal data only. Future work should test other hospitals. "
              "Code and weights are not available.")],
        ],
        "table": [["Model", "AUC", "Sensitivity", "Specificity"],
                  ["DenseNet-121", "0.89", "0.82", "0.80"],
                  ["Histogram baseline", "0.68", "0.61", "0.66"]],
    },
    "fictional_cxr_image_split.pdf": {
        "title": "Teaching Study B: Chest Radiograph Pneumonia Classification Using an Image-Level "
                 "Split",
        "pages": [
            [("Abstract", "We describe an invented study reporting 94.1% accuracy for pneumonia "
              "classification on chest radiographs using a ResNet-50 network."),
             ("Introduction", "The objective was to classify pneumonia from pediatric chest "
              "radiographs collected at one clinic."),
             ("Data and preprocessing", "The dataset contains 5,800 images from 2,000 pediatric "
              "patients. Images were split at random by image into 80% training and 20% test, so "
              "the same patient could appear in both sets. No validation set was used. Images "
              "were resized to 224 pixels with random horizontal flips.")],
            [("Methods", "A ResNet-50 network was trained with stochastic gradient descent for 50 "
              "epochs. No baseline model was reported."),
             ("Results", "Test accuracy was 94.1% and the F1 score was 0.93. No confidence "
              "intervals or significance tests were reported."),
             "TABLE",
             ("Limitations", "The image-level split may leak patient information and inflate "
              "accuracy. The threshold was chosen on the test set. External testing was not "
              "performed."),
             ("Conclusion", "The invented results look strong but should be read with caution "
              "because of possible leakage.")],
        ],
        "table": [["Metric", "Value"], ["Accuracy", "94.1%"], ["F1 score", "0.93"]],
    },
    "fictional_mri_segmentation.pdf": {
        "title": "Teaching Study C: Brain Tumor Segmentation on MRI with a Small Multi-Center "
                 "Cohort",
        "pages": [
            [("Abstract", "We describe an invented multi-center study of brain tumor segmentation "
              "on MRI. A 3D U-Net reached a mean Dice score of 0.81 on an external test center."),
             ("Introduction", "Manual tumor delineation is slow. The objective was to measure "
              "segmentation overlap at a center not used for training."),
             ("Data and preprocessing", "The cohort has 310 MRI volumes from three centers. Two "
              "centers supplied 250 volumes for training and validation, and the third center "
              "supplied 60 volumes for external testing. Volumes were skull stripped and "
              "resampled to 1 mm spacing.")],
            [("Methods", "A 3D U-Net was trained with Dice loss for 200 epochs using five-fold "
              "cross-validation on the training centers. The baseline was a 2D U-Net."),
             ("Results", "On the external center the 3D U-Net reached a mean Dice score of 0.81, "
              "compared with 0.74 for the 2D baseline (paired Wilcoxon p < 0.01). The 95th "
              "percentile Hausdorff distance was 7.2 mm."),
             "TABLE",
             ("Limitations", "The external test set is small and from one scanner vendor. "
              "Inter-rater variability was not measured."),
             ("Conclusion", "Segmentation overlap held up at one external center in this invented "
              "example. Future work should measure inter-rater agreement.")],
        ],
        "table": [["Model", "Dice", "HD95 (mm)"], ["3D U-Net", "0.81", "7.2"],
                  ["2D U-Net", "0.74", "11.5"]],
    },
}


def build(name: str, paper: dict) -> None:
    styles = getSampleStyleSheet()
    story = [Paragraph(paper["title"], styles["Title"]), Paragraph(NOTICE, styles["Italic"])]
    for number, page in enumerate(paper["pages"]):
        if number:
            story.append(PageBreak())
        for block in page:
            if block == "TABLE":
                table = Table(paper["table"])
                table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                                           ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))
                story += [Spacer(1, 8), table, Spacer(1, 8)]
            else:
                heading, text = block
                story += [Paragraph(heading, styles["Heading2"]),
                          Paragraph(text.replace("<", "&lt;"), styles["BodyText"])]
    SimpleDocTemplate(str(HERE / name), title=paper["title"], author="Citeluma teaching material",
                      invariant=1).build(story)


if __name__ == "__main__":
    for filename, content in PAPERS.items():
        build(filename, content)
