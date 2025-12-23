import requests
from cloud_app.common.config import cfg
from loguru import logger

def get_feature_data_in_local(feature_name: str):
    try:
        url = f"{cfg.agent_domain}/api/rule/{feature_name}"
        response = requests.get(url, headers={"X-Api-Key": cfg.agent_api_key})
        if response.status_code == 200:
            return response.json()
        else:
            logger.warning(f"Warning: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        logger.error(f"Error when fetching feature data: {str(e)}")
        raise e
