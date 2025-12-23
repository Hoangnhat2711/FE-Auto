import requests
from loguru import logger
from dataclasses import dataclass

@dataclass
class TrackingRequest:
    event_type: str
    camera_code: str
    site: str
    number: int = 1

@dataclass
class EventsByRuleRequest:
    event_type: str
    site: str

@dataclass
class EventsByEvidenceRequest:
    event_type: str
    site: str
    llava_status: str
    status: str
    rule_type: str

def post_to_tracking(event_collector_url: str, data: TrackingRequest):
    try:
        response = requests.post(f"{event_collector_url}/trackings", json=vars(data))
        logger.info(f"Sent tracking event with {data.number} trackings. Response: {response.json()}")
        return response.json()
    except Exception as e:
        logger.error(f"Error: Failed to send tracking event.")
        return None

def post_to_events_by_rule(event_collector_url: str, data: EventsByRuleRequest):
    try:
        response = requests.post(f"{event_collector_url}/events-by-rule", json=vars(data))
        logger.info(f"Sent events by rule request. Response: {response.json()}")
        return response.json()
    except Exception as e:
        logger.error(f"Error: Failed to send events by rule request.")
        return None

def post_to_events_by_evidence(event_collector_url: str, data: EventsByEvidenceRequest):
    try:
        response = requests.post(f"{event_collector_url}/events-by-evidence", json=vars(data))
        logger.info(f"Sent events by evidence request. Response: {response.json()}")
        return response.json()
    except Exception as e:
        logger.error(f"Error: Failed to send events by evidence request.")
        return None