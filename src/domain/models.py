"""
Domain Models — Pydantic schemas for healthcare entities.
Integrates the official Virtue Foundation extraction models.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════════════════
# Official Virtue Foundation Schemas (from prompts_and_pydantic_models)
# ═══════════════════════════════════════════════════════════════════════════════

class BaseOrganization(BaseModel):
    """Base model containing shared fields between Facility and NGO."""
    name: str = Field(..., description="Official name of the organization")
    phone_numbers: Optional[List[str]] = Field(None)
    officialPhone: Optional[str] = Field(None)
    email: Optional[str] = Field(None)
    websites: Optional[List[str]] = Field(None)
    officialWebsite: Optional[str] = Field(None)
    yearEstablished: Optional[int] = Field(None)
    acceptsVolunteers: Optional[bool] = Field(None)
    facebookLink: Optional[str] = Field(None)
    twitterLink: Optional[str] = Field(None)
    linkedinLink: Optional[str] = Field(None)
    instagramLink: Optional[str] = Field(None)
    logo: Optional[str] = Field(None)
    address_line1: Optional[str] = Field(None)
    address_line2: Optional[str] = Field(None)
    address_line3: Optional[str] = Field(None)
    address_city: Optional[str] = Field(None)
    address_stateOrRegion: Optional[str] = Field(None)
    address_zipOrPostcode: Optional[str] = Field(None)
    address_country: Optional[str] = Field(None)
    address_countryCode: Optional[str] = Field(None)


class Facility(BaseOrganization):
    """Pydantic model for facility structured output extraction."""
    facilityTypeId: Optional[Literal["hospital", "pharmacy", "doctor", "clinic", "dentist"]] = None
    operatorTypeId: Optional[Literal["public", "private"]] = None
    affiliationTypeIds: Optional[List[Literal[
        "faith-tradition", "philanthropy-legacy", "community", "academic", "government"
    ]]] = None
    description: Optional[str] = None
    area: Optional[int] = None
    numberDoctors: Optional[int] = None
    capacity: Optional[int] = None


class NGO(BaseOrganization):
    """Pydantic model for NGO structured output extraction."""
    countries: Optional[List[str]] = None
    missionStatement: Optional[str] = None
    missionStatementLink: Optional[str] = None
    organizationDescription: Optional[str] = None


class FacilityFacts(BaseModel):
    """Free-form facts extracted from unstructured text."""
    procedure: Optional[List[str]] = Field(
        default_factory=list,
        description="Clinical services — medical/surgical interventions and diagnostic procedures."
    )
    equipment: Optional[List[str]] = Field(
        default_factory=list,
        description="Physical medical devices and infrastructure."
    )
    capability: Optional[List[str]] = Field(
        default_factory=list,
        description="Medical capabilities defining what level and types of care the facility can deliver."
    )


class OrganizationExtractionOutput(BaseModel):
    """Output of organization extraction from raw text."""
    ngos: Optional[List[str]] = Field(default_factory=list)
    facilities: Optional[List[str]] = Field(default_factory=list)
    other_organizations: Optional[List[str]] = Field(default_factory=list)


class MedicalSpecialties(BaseModel):
    """Extracted medical specialties for a facility."""
    specialties: Optional[List[str]] = Field(
        default_factory=list,
        description="Medical specialties associated with the organization"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Application-specific Models
# ═══════════════════════════════════════════════════════════════════════════════

class Anomaly(BaseModel):
    """A detected anomaly or suspicious claim in facility data."""
    facility_name: str
    pk_unique_id: int
    type: Literal["SUSPICIOUS_CLAIM", "INCOMPLETE_DATA", "DATA_QUALITY"]
    severity: Literal["HIGH", "MEDIUM", "LOW"]
    description: str
    citation_row: int
    recommendation: str


class DesertScore(BaseModel):
    """Medical desert severity score for a region."""
    region: str
    total_facilities: int
    hospitals: int
    clinics: int
    unique_specialties: int
    specialties_list: List[str]
    missing_critical_services: List[str]
    n_missing_critical: int
    total_doctors_recorded: float
    avg_completeness: float
    desert_severity_score: float


class Citation(BaseModel):
    """A data citation linking an agent output to a source row."""
    source: str
    facility: str
    location: Optional[str] = None
    relevance_score: Optional[float] = None
    type: Optional[str] = None
    severity: Optional[str] = None


class AgentStep(BaseModel):
    """Trace of a single agent execution step."""
    agent: str
    input: str
    output: str
    duration_ms: int
    data_used: Optional[List[str]] = Field(default_factory=list)


class QueryResult(BaseModel):
    """Complete result from the multi-agent pipeline."""
    query: str
    response: str
    citations: List[Citation] = Field(default_factory=list)
    agent_trace: List[AgentStep] = Field(default_factory=list)
    map_data: Optional[List[dict]] = None
    anomalies_found: int = 0
    facilities_found: int = 0
