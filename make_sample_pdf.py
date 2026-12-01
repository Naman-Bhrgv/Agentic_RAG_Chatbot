"""Regenerate the made-up sample documents (needs: pip install reportlab)."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

HANDBOOK = [
    ("Larkspur Labs Employee Handbook (fictional sample)", [
        ("About this handbook",
         "Larkspur Labs is an invented company used to test document search. This "
         "handbook applies to all full-time employees from 1 January 2026. Questions "
         "about any policy should go to the People Team at the weekly Thursday drop-in."),
        ("Working hours",
         "The standard working week is 38 hours. Core hours, when everyone should be "
         "reachable, are 10:00 to 15:00 Monday to Friday. Outside core hours, "
         "employees arrange their own schedule with their manager."),
    ]),
    ("Time off", [
        ("Annual leave",
         "Full-time employees receive 24 days of paid annual leave each calendar year, "
         "in addition to public holidays. Up to 5 unused days may be carried over and "
         "must be used by 31 March. Requests longer than 10 consecutive days need "
         "approval at least six weeks in advance."),
        ("Sick leave",
         "Employees receive 10 days of paid sick leave per year. A doctor's note is "
         "required for any absence longer than 3 consecutive working days."),
        ("Parental leave",
         "Primary caregivers receive 18 weeks of fully paid parental leave. Secondary "
         "caregivers receive 6 weeks. Both require 12 months of service."),
    ]),
    ("Remote work", [
        ("Where you can work",
         "Employees may work from home up to 3 days per week. Tuesday is the shared "
         "office day. Working from another country is allowed for up to 20 working "
         "days per year and needs written approval from a manager and the Finance team."),
        ("Home office budget",
         "New starters can claim up to 400 euros for a chair, desk or monitor within "
         "their first 90 days. Receipts are required."),
    ]),
    ("Expenses and travel", [
        ("Claiming expenses",
         "Submit expense claims within 30 days of purchase through the finance portal. "
         "Approved claims are reimbursed with the next monthly salary payment."),
        ("Travel limits",
         "Train travel is preferred for journeys under 6 hours. Economy class is "
         "required for all flights. Hotels are capped at 160 euros per night. The "
         "daily meal allowance while travelling is 45 euros."),
    ]),
    ("Security and IT", [
        ("Passwords and devices",
         "All accounts must use the company password manager and two-factor "
         "authentication. Laptops lock automatically after 5 minutes of inactivity."),
        ("Lost or stolen equipment",
         "Report a lost or stolen device to the IT helpdesk within 2 hours. The "
         "helpdesk will wipe the device remotely. Reference code SEC-117 must be "
         "included in the incident report."),
        ("Equipment refresh",
         "Laptops are replaced every 4 years, or sooner if IT confirms a fault."),
    ]),
]


SECURITY = [
    ("IT Security Policy (fictional sample)", [
        ("Scope",
         "This policy covers every account, laptop and phone used for Larkspur Labs "
         "work. The IT team reviews it each January."),
        ("Passwords and sign-in",
         "Passwords must be at least 14 characters and stored in the company password "
         "manager. Two-factor authentication is mandatory. Never share a password, "
         "even with the IT helpdesk. Screens lock after 5 minutes without activity."),
    ]),
    ("Networks and devices", [
        ("Public networks",
         "Turn on the company VPN before using Wi-Fi in cafes, hotels, airports or "
         "any other public place."),
        ("Removable storage",
         "USB sticks and external hard drives are blocked on company laptops. Share "
         "files through the approved cloud drive instead."),
        ("Installing software",
         "Ask the IT helpdesk for approval before installing any new application or "
         "browser extension. Requests are normally answered within 2 working days."),
        ("Personal phones",
         "A personal phone may receive work email only after it is enrolled in mobile "
         "device management."),
    ]),
    ("Handling information", [
        ("Data classification",
         "Information is labelled Public, Internal, Confidential or Restricted. "
         "Customer records, salary data and contracts are Confidential. Encryption "
         "keys and production credentials are Restricted."),
        ("Access reviews",
         "System owners review who has access every quarter and remove accounts that "
         "are no longer needed."),
    ]),
    ("Incidents", [
        ("Phishing and suspicious messages",
         "Do not open links or attachments in an unexpected message. Use the Report "
         "Phishing button in the mail client, then delete the message."),
        ("Missing devices",
         "A lost or stolen laptop or phone is a Severity 1 incident. Tell the IT "
         "helpdesk within 2 hours so the device can be wiped remotely."),
    ]),
]

TRAVEL = [
    ("Travel and Expense Policy (fictional sample)", [
        ("Before you travel",
         "Every business trip needs manager approval. Book flights and hotels in the "
         "travel portal at least 14 days before departure."),
        ("Transport",
         "Choose the train for journeys under 6 hours. All flights are booked in "
         "economy class, including long-haul flights."),
    ]),
    ("Accommodation and meals", [
        ("Hotels",
         "The hotel cap is 160 euros per night in every city. A higher rate needs "
         "written approval from Finance before booking."),
        ("Meals",
         "Travellers receive a daily meal allowance of 45 euros. It is reduced when "
         "lunch or dinner is provided by a conference or host."),
        ("Client entertainment",
         "Meals with clients are limited to 60 euros per person and must list the "
         "names of everyone attending."),
    ]),
    ("Getting around", [
        ("Using your own car",
         "Business journeys in a private car are paid at 0.30 euros per kilometre. "
         "Tolls and airport parking are reimbursed with a receipt."),
        ("Taxis",
         "Taxis are allowed late in the evening, with heavy luggage, or when public "
         "transport is not available."),
    ]),
    ("Claims", [
        ("Submitting a claim",
         "Upload expense claims to the finance portal within 30 days of purchase. A "
         "receipt is required for any amount over 15 euros."),
        ("Not reimbursed",
         "The company does not pay for minibar items, traffic fines, in-room films, "
         "personal shopping or upgrades chosen for comfort."),
    ]),
]

ENGINEERING = [
    ("Engineering Onboarding Guide (fictional sample)", [
        ("Your first week",
         "Each new engineer is paired with a buddy for the first 6 weeks. The goal "
         "for week one is to ship a small change to production with your buddy."),
        ("Development environment",
         "On day one, clone the starter repository and run the bootstrap script. It "
         "installs the language toolchains, starts local databases and runs the tests."),
        ("Repository access",
         "Your buddy adds you to the engineering group, which grants access to the "
         "code repositories and the staging cloud account."),
    ]),
    ("Writing and reviewing code", [
        ("Branches",
         "Work on short-lived branches taken from main. Aim to merge within 3 days."),
        ("Code review",
         "Every pull request needs 2 approvals, including one from the team that owns "
         "the code. Reviewers should respond within one working day."),
        ("Testing",
         "New code needs automated tests. The build fails if test coverage drops "
         "below 80 percent."),
    ]),
    ("Releases and on-call", [
        ("Deployments",
         "Deploy to production Monday to Thursday between 09:00 and 16:00. No "
         "releases on Fridays or the day before a public holiday."),
        ("On-call rotation",
         "Engineers join the on-call rotation after 3 months. Each on-call week is "
         "paid an extra 150 euros. Pages must be acknowledged within 15 minutes."),
        ("After a production incident",
         "The on-call engineer writes a blameless review within 5 working days."),
    ]),
]

OFFICE = [
    ("Office and Facilities Guide (fictional sample)", [
        ("Entry badges",
         "Wear your badge at all times in the building. If you lose it, tell the front "
         "desk so it can be cancelled. A replacement costs 10 euros."),
        ("Visitors",
         "Register guests in the front desk system at least one day ahead. Visitors "
         "sign in on arrival and are escorted by their host."),
    ]),
    ("Desks and meeting rooms", [
        ("Desk booking",
         "Book a desk in the workspace app before coming in. Tuesday is the shared "
         "office day, so desks fill up early."),
        ("Meeting rooms",
         "Meeting rooms can be reserved for up to 2 hours at a time. A booking is "
         "released if nobody arrives within 10 minutes."),
    ]),
    ("Building services", [
        ("Bikes and parking",
         "A locked bike store with 30 spaces is in the basement, next to the showers. "
         "Car parking is limited to 12 spaces and is booked weekly."),
        ("Kitchen",
         "Coffee, tea and fruit are free. Label your food in the fridge, which is "
         "cleared out every Friday afternoon."),
    ]),
    ("Health and safety", [
        ("Fire evacuation",
         "When the alarm sounds, leave by the nearest stairs and gather at the "
         "assembly point in the north car park. Do not use the lifts."),
        ("First aid",
         "First aiders are listed on the noticeboard beside the kitchen. First aid "
         "kits and a defibrillator are kept at the front desk."),
    ]),
]

DOCUMENTS = {
    "sample_handbook.pdf": HANDBOOK,
    "it_security_policy.pdf": SECURITY,
    "travel_expense_policy.pdf": TRAVEL,
    "engineering_onboarding.pdf": ENGINEERING,
    "office_facilities_guide.pdf": OFFICE,
}


def build(path: Path, pages: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = []
    for number, (title, sections) in enumerate(pages):
        if number:
            story.append(PageBreak())
        story.append(Paragraph(title, styles["Title"]))
        for heading, body in sections:
            story += [Paragraph(heading, styles["Heading2"]),
                      Paragraph(body, styles["BodyText"]), Spacer(1, 12)]
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


if __name__ == "__main__":
    for name, pages in DOCUMENTS.items():
        output = Path(__file__).parent / "data" / name
        build(output, pages)
        print(f"Wrote {output}")
