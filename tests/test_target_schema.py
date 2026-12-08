"""
Regression tests for strict target placement JSON export schema (ResumeJSONSchema / to_target_resume_json).
"""

from __future__ import annotations

from src.schemas import (
    EducationItem,
    Metadata,
    Profile,
    Project,
    ResumeJSONSchema,
    ResumeOutput,
    TechnicalSkills,
    to_target_resume_json,
)


def test_to_target_resume_json_matches_exact_placement_schema_structure():
    """Converts ResumeOutput into the complete lossless nested JSON format (excluding internal metadata)."""
    parsed = ResumeOutput(
        profile=Profile(
            full_name="Kanika Bhevandia",
            email="kbhevandia@gmail.com",
            phone="+91-8319989870",
            location=None,
            github_url="https://github.com/Kanika-bhevandia26",
            linkedin_url=None,
            portfolio_url=None,
            summary="Aspiring Java backend developer.",
        ),
        education=[
            EducationItem(
                institution="Lakshmi Narain College of Technology, Bhopal",
                degree="B.Tech",
                field_of_study="Computer Science & Engineering",
                start_date="2023",
                end_date="2027",
                grade_or_gpa="8.23/10",
            ),
            EducationItem(
                institution="Central School",
                degree="Class XII",
                end_date="2023",
                grade_or_gpa="88.4%",
            ),
            EducationItem(
                institution="Central School",
                degree="Class X",
                end_date="2021",
                grade_or_gpa="88.2%",
            ),
        ],
        technical_skills=TechnicalSkills(
            technologies=["Java", "HTML", "CSS", "JavaScript", "Spring Boot", "MySQL", "Git"]
        ),
        projects=[
            Project(
                title="Portfolio App — Personal Showcase",
                description="Built responsive pages.",
                technologies=["React.js", "JavaScript", "HTML", "CSS"],
                features=["Responsive UI"],
                achievements=["Featured in college showcase"],
            )
        ],
        experience=[],
        certifications=["Java and Spring Boot Development Certification (2025)"],
        achievements=["Hackathon Winner (2025)"],
        metadata=Metadata(
            created_at="2026-12-08T00:00:00Z",
            parsed_at="2026-12-08T00:00:00Z",
            file_name="kanika.pdf",
            file_hash="hash123",
            file_size_bytes=2048,
        ),
    )

    out = to_target_resume_json(parsed)

    # Top-level keys match complete lossless schema format (excluding metadata)
    assert set(out.keys()) == {
        "profile",
        "education",
        "technical_skills",
        "projects",
        "experience",
        "achievements",
        "certifications",
    }
    assert out["profile"] == {
        "full_name": "Kanika Bhevandia",
        "contact": {
            "email": "kbhevandia@gmail.com",
            "phone": "+91-8319989870",
            "location": None,
        },
        "links": {
            "github": "https://github.com/Kanika-bhevandia26",
            "linkedin": None,
            "portfolio": None,
        },
        "summary": "Aspiring Java backend developer.",
    }
    assert out["education"]["degree"] == {
        "institution": "Lakshmi Narain College of Technology, Bhopal",
        "Course": "B.Tech",
        "specialization": "Computer Science & Engineering",
        "start_year": 2023,
        "end_year": 2027,
        "cgpa": 8.23,
        "backlogs": None,
    }
    assert out["education"]["schooling"]["class_10_percentage"] == 88.2
    assert out["education"]["schooling"]["class_12_percentage"] == 88.4
    assert len(out["education"]["entries"]) == 3
    assert out["technical_skills"]["skills"] == [
        "Java", "HTML", "CSS", "JavaScript", "Spring Boot", "MySQL", "Git"
    ]
    assert out["projects"][0]["name"] == "Portfolio App"
    assert out["projects"][0]["subtitle"] == "Personal Showcase"
    assert out["projects"][0]["description"] == "Built responsive pages."
    assert out["projects"][0]["technologies"] == ["React.js", "JavaScript", "HTML", "CSS"]
    assert out["projects"][0]["features"] == ["Responsive UI"]
    assert out["projects"][0]["achievements"] == ["Featured in college showcase"]
    assert out["experience"] == []
    assert len(out["achievements"]) == 1
    assert out["achievements"][0]["title"] == "Hackathon Winner (2025)"
    assert len(out["certifications"]) == 1
    assert "Java and Spring Boot" in out["certifications"][0]["name"]
    assert out["certifications"][0]["year"] == 2025
    assert set(out["certifications"][0]["skills"]) == {"Java", "Spring Boot"}

    # Validate round-trip conformance against ResumeJSONSchema
    validated = ResumeJSONSchema.model_validate(out)
    assert validated.education.degree.Course == "B.Tech"
