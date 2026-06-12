from pydantic import BaseModel
from typing import Optional

class MatchResult(BaseModel):
    """
    Represents the result of comparing a live face embedding 
    against the known identity database.
    """
    # The database ID of the matched person. None if Unknown.
    identity_id: Optional[int]
    
    # The name of the matched person, or "Unknown"
    name: str
    
    # The role of the matched person, or "Unknown"
    role: str
    
    # Cosine similarity score [-1.0, 1.0]
    confidence: float
    
    # True if the confidence score meets the threshold for a valid match
    is_match: bool
