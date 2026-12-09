"""Pydantic schemas for C4 Step 1 (College Information) extraction."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class Step1CollegeInfo(BaseModel):
    """Structured fields for C4 Step 1 (College Information)."""

    # Identity & Basic
    college_name: Optional[str] = Field(None, description="Official full university name")
    short_form: Optional[str] = Field(None, description="Common short name, e.g. VIT Vellore")
    former_college_name: Optional[str] = Field(None, description="Former name if applicable")
    university_type: Optional[str] = Field(
        None, description="e.g. Deemed to be, Private, Central, State, Autonomous, Open"
    )
    year_founded: Optional[int] = Field(
        None, ge=1800, le=2026, description="Year the university was established"
    )
    website: Optional[str] = Field(None, description="Official website URL")
    gender_accepted: Optional[str] = Field(
        None, description="e.g. all, male, female (co-ed is 'all')"
    )

    # Location & Contact
    address: Optional[str] = Field(None, description="Street/campus address")
    pincode: Optional[str] = Field(None, description="6-digit postal pincode")
    latitude: Optional[str] = Field(None, description="Campus latitude if explicitly stated")
    longitude: Optional[str] = Field(None, description="Campus longitude if explicitly stated")
    location_ll: Optional[str] = Field(None, description="Full location string")
    college_map_location_name: Optional[str] = Field(None, description="Map location name")
    state_name: Optional[str] = Field(None, description="State name")
    city_name: Optional[str] = Field(None, description="City name")
    emails: list[str] = Field(default_factory=list, description="Official contact/placement emails")
    landlines: list[str] = Field(default_factory=list, description="Official landline numbers")
    mobiles: list[str] = Field(default_factory=list, description="Official mobile numbers")

    # Stats & Leadership
    college_strength: Optional[int] = Field(None, description="Total student strength/enrollment")
    boy_ratio: Optional[int] = Field(None, ge=0, le=100, description="Male student percentage")
    girl_ratio: Optional[int] = Field(None, ge=0, le=100, description="Female student percentage")
    total_faculty: Optional[int] = Field(None, description="Total number of faculty members")
    faculty_with_phd: Optional[int] = Field(None, description="Number of faculty with PhD")
    faculty_student_ratio: Optional[str] = Field(None, description="e.g. 1:15")
    designation: Optional[str] = Field(None, description="Head of institution designation, e.g. Chancellor")
    fac_name: Optional[str] = Field(None, description="Head of institution name, e.g. Dr. G. Viswanathan")

    source_urls: list[str] = Field(default_factory=list, description="URLs used for extraction")


class Step5Placements(BaseModel):
    """Structured scalar fields for C4 Step 5 (Placements)."""

    highest_salary: Optional[int] = Field(
        None,
        description="Highest annual salary/package in raw INR integer (e.g. 10000000 for 1 Crore, 8800000 for 88 LPA)",
    )
    average_salary: Optional[int] = Field(
        None,
        description="Average annual salary/package in raw INR integer (e.g. 990000 for 9.90 LPA)",
    )
    placement_percentage: Optional[str] = Field(
        None, description="Placement percentage number (e.g. 85)"
    )
    placement_title: Optional[str] = Field(None, description="Placement section headline/title")
    source_urls: list[str] = Field(default_factory=list, description="URLs used for extraction")
