"""Generate the bundled sample circular PDFs for the helpdesk demo.

The circulars are synthetic documents created for demonstration purposes.
They are intentionally realistic and include:
  * two attendance circulars that contradict each other,
  * library, scholarship, examination, and hostel circulars,
  * an enquiry (hostel late fee) that these documents do not answer.
"""

from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "sample_documents"
ORIGINAL_PDFS = {
    ROOT / "CMRIT_Info_Handbook_24-25_-_Seepathi_Abhishek.pdf": "CMRIT_Information_Handbook_2024-25.pdf",
    ROOT / "B.Tech_IT_2019-2020.pdf": "VIT_BTech_IT_Curriculum_2019-20.pdf",
}

CIRCULARS = [
    {
        "file": "Circular_Attendance_Relaxation_July_2025.pdf",
        "ref": "CMRIT/ACAD/2025/17",
        "date": "10 July 2025",
        "subject": "Attendance relaxation for final-year students during placement season",
        "body": [
            "In partial modification of the attendance requirement stated in the CMRIT "
            "Information Handbook 2024-25, it is notified that final-year B.Tech students "
            "(2022-2026 batch) may be permitted a minimum attendance of 70% in the current "
            "semester, provided the absence is attributable to placement training, internship "
            "interviews, or campus recruitment drives.",
            "Such relaxation requires the prior recommendation of the Training and Placement "
            "Officer and the approval of the Head of the Department. The relaxation does not "
            "apply to laboratory courses. No further condonation below 70% shall be considered.",
            "Students availing this relaxation must submit supporting documents to the class "
            "coordinator within seven days of the absence.",
        ],
        "signature": ["(Dr. A. Usha Bala)", "Principal"],
    },
    {
        "file": "Circular_Attendance_Mandatory_August_2025.pdf",
        "ref": "CMRIT/ACAD/2025/21",
        "date": "01 August 2025",
        "subject": "Clarification on the minimum attendance requirement",
        "body": [
            "With reference to Circular CMRIT/ACAD/2025/17 dated 10 July 2025, it is clarified "
            "that the minimum attendance requirement of 75% prescribed in the CMRIT Information "
            "Handbook 2024-25 remains in force for all students, including final-year students.",
            "The earlier circular is kept in abeyance pending review by the Academic Council. "
            "Students falling below 75% may apply for condonation only on documented medical "
            "grounds. In no case shall attendance below 65% be condoned.",
            "Class coordinators shall display the updated attendance statement on the notice "
            "board every fortnight.",
        ],
        "signature": ["(Dr. A. Usha Bala)", "Principal"],
    },
    {
        "file": "Circular_Library_Access_2025.pdf",
        "ref": "CMRIT/LIB/2025/09",
        "date": "15 July 2025",
        "subject": "Central Library timings, borrowing limits, and late fees",
        "body": [
            "The Central Library will function from 8:00 AM to 9:00 PM on Monday to Friday and "
            "from 9:00 AM to 5:00 PM on Saturday. The library remains closed on Sundays and "
            "public holidays.",
            "Undergraduate students may borrow up to four books at a time for a period of "
            "fourteen days. Each book may be renewed twice for seven days per renewal. A late "
            "fee of Rs. 2 per book per day will be charged after the due date, subject to a "
            "maximum of Rs. 200 per book.",
            "Reference books, journals, project reports, and the SC/ST book bank collection are "
            "for in-library use only. Identity cards are mandatory for entry and borrowing. "
            "Bags must be left at the property counter.",
            "For queries, contact the Librarian at librarian@cmritonline.ac.in.",
        ],
        "signature": ["(Librarian)", "Central Library"],
    },
    {
        "file": "Circular_Scholarship_Deadlines_2025.pdf",
        "ref": "CMRIT/SCH/2025/12",
        "date": "20 August 2025",
        "subject": "Scholarship applications and deadlines for AY 2025-26",
        "body": [
            "Applications for the National Scholarship Portal (NSP) scheme for SC, ST, BC, and "
            "EBC students for the academic year 2025-26 must be submitted online by "
            "31 October 2025. The annual family income limit is Rs. 2.50 lakh for SC/ST "
            "students and Rs. 1.50 lakh for BC/EBC students.",
            "The institutional merit scholarship is available to the top 5% of each branch with "
            "a CGPA of at least 8.5. Merit scholarship applications are due 15 November 2025.",
            "Applicants must attach an income certificate, caste certificate (where "
            "applicable), Aadhaar card, bank passbook, and the previous semester marksheet. "
            "Late or incomplete applications will not be considered.",
            "Contact: Scholarship Section, Room A-102 (scholarships@cmritonline.ac.in).",
        ],
        "signature": ["(Registrar)"],
    },
    {
        "file": "Circular_Examination_Revaluation_2025.pdf",
        "ref": "CMRIT/EXAM/2025/06",
        "date": "05 September 2025",
        "subject": "Revaluation and re-totalling of end-semester answer scripts",
        "body": [
            "Students may apply for revaluation or re-totalling within seven working days from "
            "the date of publication of results. The fee is Rs. 500 per subject for revaluation "
            "and Rs. 200 per subject for re-totalling.",
            "Re-totalling is permitted only for arithmetic errors. Revaluation is available for "
            "descriptive theory papers. Revised results will be declared within 21 days of the "
            "last date of application.",
            "Revaluation is not permitted for practical examinations, internal assessments, or "
            "project viva. A photocopy of the answer script may be obtained on request after "
            "the revaluation window closes. Marks once revised are final.",
        ],
        "signature": ["(Controller of Examinations)"],
    },
    {
        "file": "Circular_Hostel_Leave_2025.pdf",
        "ref": "CMRIT/HOSTEL/2025/03",
        "date": "12 July 2025",
        "subject": "Hostel leave, visitors, and mess timings",
        "body": [
            "Hostel residents proceeding on leave must submit the leave form to the warden at "
            "least 24 hours in advance. Parent confirmation is required for leave exceeding "
            "two days.",
            "The hostel gate closes at 9:30 PM. Late entry is permitted only with the written "
            "approval of the warden. Visitors are allowed in the visitors' room between "
            "10:00 AM and 6:00 PM; visitors are not permitted inside residential rooms.",
            "Mess timings are 7:30 AM to 9:00 AM, 12:30 PM to 2:00 PM, and 7:30 PM to 9:00 PM.",
        ],
        "signature": ["(Warden)", "Hostel Administration"],
    },
]


def _add_wrapped_text(
    page: pymupdf.Page, rect: pymupdf.Rect, text: str, fontsize: float, color=(0, 0, 0)
) -> None:
    """Insert wrapped text into a rectangle (ASCII only to keep Helvetica happy)."""
    wrapped = "\n".join(
        textwrap.fill(paragraph, width=88) for paragraph in text.split("\n")
    )
    page.insert_textbox(
        rect,
        wrapped,
        fontsize=fontsize,
        fontname="helv",
        color=color,
        lineheight=1.35,
    )


def build_circular(spec: dict) -> Path:
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)

    page.insert_text((60, 70), "CMRIT", fontsize=20, fontname="hebo", color=(0.10, 0.25, 0.55))
    page.insert_text((60, 95), "INSTITUTE OF TECHNOLOGY", fontsize=10, fontname="helv", color=(0.3, 0.3, 0.3))
    page.insert_text((60, 112), "CIRCULAR", fontsize=13, fontname="hebo", color=(0.10, 0.25, 0.55))
    page.draw_line((60, 120), (535, 120), color=(0.10, 0.25, 0.55), width=1.2)

    page.insert_text((60, 142), f"Ref: {spec['ref']}", fontsize=9, fontname="helv")
    page.insert_text((380, 142), f"Date: {spec['date']}", fontsize=9, fontname="helv")

    _add_wrapped_text(
        page,
        pymupdf.Rect(60, 165, 535, 215),
        "Subject: " + spec["subject"],
        fontsize=11,
        color=(0.15, 0.15, 0.15),
    )

    y = 230
    for paragraph in spec["body"]:
        wrapped = textwrap.fill(paragraph, width=92)
        height = 18 * (wrapped.count("\n") + 1) + 14
        leftover = page.insert_textbox(
            pymupdf.Rect(60, y, 535, y + height),
            wrapped,
            fontsize=10.5,
            fontname="helv",
            lineheight=1.45,
        )
        if leftover < 0:
            raise RuntimeError(
                f"Body text did not fit for {spec['file']}; shorten the circular."
            )
        y += height + 10

    y += 24
    for line in spec["signature"]:
        page.insert_text((380, y), line, fontsize=10, fontname="helv")
        y += 18

    page.insert_text(
        (60, 810),
        "Synthetic sample document generated for the Campus Policy Helpdesk demo.",
        fontsize=7.5,
        fontname="helv",
        color=(0.55, 0.55, 0.55),
    )

    output = SAMPLE_DIR / spec["file"]
    document.save(output)
    document.close()
    return output


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    for source, destination_name in ORIGINAL_PDFS.items():
        if source.exists():
            destination = SAMPLE_DIR / destination_name
            shutil.copy2(source, destination)
            print(f"copied {source.name} -> {destination.name}")
        else:
            print(f"WARNING: missing source PDF {source}")

    for spec in CIRCULARS:
        path = build_circular(spec)
        print(f"generated {path.name}")

    print("\nSample documents:")
    for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
        print(f"  {pdf.name:<55} {pdf.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
