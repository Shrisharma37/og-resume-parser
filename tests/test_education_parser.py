"""
tests/test_education_parser.py
Unit tests verifying date range parsing and education parsing accuracy.
"""

from src.parsers.date_parser import parse_date_range
from src.parsers.education_parser import parse_education_section


def test_date_range_no_character_splitting_bug():
    """
    CRITICAL TEST: Ensures 'October 2022 to December 2026' does not split on 't' and 'o'
    into 'Oc' and 'ber'.
    """
    start, end = parse_date_range("October 2022 to December 2026")
    assert start == "Oct 2022"
    assert end == "Dec 2026"


def test_date_range_hyphens_and_present():
    start, end = parse_date_range("June 2023 - Present")
    assert start == "Jun 2023"
    assert end == "Present"

    start, end = parse_date_range("2020 – 2024")
    assert start == "2020"
    assert end == "2024"


def test_single_graduation_year():
    start, end = parse_date_range("Graduated in 2024")
    assert start is None
    assert end == "2024"


def test_education_parsing_degree_first_order():
    """Validates layout where degree is on line 1 and institution is on line 2."""
    sample_text = """
    Bachelor of Technology in Computer Science and Engineering
    LNCT Bhopal
    2022 - 2026
    CGPA: 8.5
    """
    items = parse_education_section(sample_text)
    assert len(items) == 1
    edu = items[0]
    assert edu.institution == "LNCT Bhopal"
    assert "Bachelor of Technology" in edu.degree
    assert "Computer Science" in edu.field_of_study
    assert edu.start_date == "2022"
    assert edu.end_date == "2026"
    assert edu.grade_or_gpa == "8.5"


def test_education_percentage_and_multiple_records():
    """Validates percentage extraction and multiple qualifications."""
    sample_text = """
    B.Tech in Information Technology
    Technocrats Institute of Technology
    2019 - 2023
    Grade: 8.2 / 10

    Class XII
    Delhi Public School
    2018 - 2019
    Percentage: 88.4%
    """
    items = parse_education_section(sample_text)
    assert len(items) == 2


def test_education_tabular_layout_and_secondary_school():
    """Validates multi-column tabular layout, secondary education (Class 12/10), and bare GPA extraction."""
    sample = """
    Education
    Year      Degree                 Institute                              Score
    2027      B.Tech CSE             Lakshmi Narain College of Technology   7.8
    2023      Class 12 Mathematics   Delhi Public School                    95.4%
    2021      Class 10               Kendriya Vidyalaya                     96.2%
    """
    items = parse_education_section(sample)
    assert len(items) == 3

    assert items[0].degree == "B.Tech"
    assert items[0].field_of_study == "CSE"
    assert items[0].institution == "Lakshmi Narain College of Technology"
    assert items[0].end_date == "2027"
    assert items[0].grade_or_gpa == "7.8"

    assert items[1].degree == "Class 12"
    assert items[1].field_of_study == "Mathematics"
    assert items[1].institution == "Delhi Public School"
    assert items[1].end_date == "2023"
    assert items[1].grade_or_gpa == "95.4%"

    assert items[2].degree == "Class 10"
    assert items[2].institution == "Kendriya Vidyalaya"
    assert items[2].end_date == "2021"
    assert items[2].grade_or_gpa == "96.2%"