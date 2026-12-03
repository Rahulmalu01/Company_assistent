from typing import Literal
from pydantic import BaseModel, Field

class Route(BaseModel):
    destination: Literal[
        "documents",
        "business_data",
        "general",
        "irrelevant"
    ] = Field(
        description=(
            "Choose documents for company policies/files; "
            "business_data for customer/order/sales records; "
            "general for ordinary questions; "
            "irrelevant only for nonsensical or inappropriate requests."
        )
    )
