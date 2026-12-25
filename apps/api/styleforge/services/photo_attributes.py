"""Single-photo vision enrichment; unavailable vision must not block saving."""

import hashlib
import logging
from styleforge.vision.clothing_analysis import (
    attributes_to_dict,
    build_analysis_prompt,
    parse_attributes,
)

logger = logging.getLogger(__name__)


def analyze_photo(client, image):
    if client is None:
        return {}
    metadata = {
        "model": getattr(client, "model", ""),
        "image_sha256": hashlib.sha256(image).hexdigest(),
        "prompt_version": "field-confidence-v1",
    }
    try:
        raw = client.analyze_image(image, build_analysis_prompt())
        if raw.get("_served_by"):
            metadata["model"]=raw["_served_by"]
        parsed = parse_attributes(raw)
        if not parsed.confidence or parsed.type == "other":
            return {"vision_analysis": {**metadata, "status": "unrecognized"}}
        return {
            "vision_analysis": {
                "attributes": attributes_to_dict(parsed),
                "confidence": parsed.confidence,
                **metadata,
                "status": "completed",
            }
        }
    except Exception as exc:
        logger.warning("photo_attribute_extraction_failed error_type=%s", type(exc).__name__)
        return {
            "vision_analysis": {**metadata, "status": "failed", "error_type": type(exc).__name__}
        }
