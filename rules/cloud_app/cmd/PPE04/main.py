"""
Person using phone in the warehouse
"""

import json

import faust
from loguru import logger

from cloud_app.common.config import cfg
from cloud_app.common.message_parser import MessageParser
from cloud_app.gateway.contract.pgdb import get_feature_data_in_local
from cloud_app.common.event_collector import post_to_events_by_rule, EventsByRuleRequest
from cloud_app.internal.controller.ppe04.camera import Camera
from cloud_app.internal.controller.ppe04.detection import Detection

logger.add(f'/logs/{cfg.app_name}' + '_{time:YYYY-MM-DD}.log',
           format="{time} {level} {message}",
           level="INFO",
           rotation="00:00",  # split log file at midnight
           retention="30 days",  # keep log file for 30 days
           enqueue=True
           )
logger.info(f"Start {cfg.app_name} service")

app = faust.App(
    cfg.app_name, broker=cfg.kafka_broker, consumer_auto_offset_reset="latest"
)
consume_topic = app.topic(cfg.kafka_deepstream_topic, key_type=bytes, value_type=bytes)
producer_topic = app.topic(cfg.kafka_evidence_topic, key_type=bytes, value_type=bytes)

cameras: dict[str, Camera] = {}


def update_cam_config(config_map, delete=False):
    global cameras

    for cam_id, config in config_map.items():
        if cam_id in cameras:
            cameras[cam_id].config = config
            logger.info(f"Camera {cam_id} updated")
        else:
            camera = Camera(cam_id, config)
            cameras[cam_id] = camera
            logger.info(f"Camera {cam_id} created")

    if delete:
        for cam_id in list(cameras.keys()):
            if cam_id not in config_map:
                logger.warning(f"Cam {cam_id} is not in config map. --->>> Remove it out of cameras")
                del cameras[cam_id]


@app.timer(interval=cfg.camera_config_update_interval)
async def update_all_config():
    config_map = get_feature_data_in_local(cfg.app_name)
    if config_map is None:
        logger.error(f"Feature {cfg.app_name} is not found")
        return
    if len(config_map) == 0:
        logger.warning(f"Feature {cfg.app_name} is empty --->>>> Disable feature")

    update_cam_config(config_map, delete=True)


@app.task()
async def init_camera_config():
    config_map = get_feature_data_in_local(cfg.app_name)
    if config_map is None:
        logger.error(f"Feature {cfg.app_name} is not found")
        return
    if len(config_map) == 0:
        logger.warning(f"Feature {cfg.app_name} is empty --->>>> Disable feature")

    update_cam_config(config_map)


@app.agent(consume_topic)
async def consumer(messages):
    async for msg_key, message in messages.items():
        extra_information = message.get("extra_information", {})
        all_config_map = extra_information.get("detectionRules", [])
        new_config_map = list(filter(lambda c: c["ruleCode"] == cfg.app_name, all_config_map))
        camera_id = message.get("extra_information", {}).get("cameraCode", None)

        if len(new_config_map) > 0:
            new_config = {camera_id: new_config_map[0]["ruleConfig"]}
            update_cam_config(new_config)

        elif extra_information.get("reloadAllConfigs", False) and cfg.app_name in extra_information.get("reloadRuleConfigs", None):
            logger.info(f"Reload all configs for {cfg.app_name}")
            await update_all_config()

        if camera_id not in cameras:
            logger.warning(f"Skip message because there is no config for camera {camera_id} in feature {cfg.app_name}.")
            continue

        # updated_rules = message.get("extra_information", {}).get("newUpdatedRules", [])
        # if cfg.app_name not in all_active_rules:
        #     logger.warning(f"Feature {cfg.app_name} is disabled, restart service")
        #
        #     await asyncio.sleep(10)
        #     continue

        # if cfg.app_name in updated_rules:
        #     await update_camera_config()

        msg_data = MessageParser.parse_message(message)
        # logger.info(msg_data)
        if not msg_data.is_ok:
            logger.error(f"Message is not valid: {msg_data}")
            continue
        cam_id = msg_data.cam_id
        frame_id = msg_data.frame_id
        video_url = msg_data.video_url
        extra_information = msg_data.extra_information

        if "detectionRules" in extra_information:
            del extra_information["detectionRules"]

        camera = cameras.get(cam_id)
        if not camera:
            # logger.error(f"Cam {cam_id} is not in cameras")
            continue
        # logger.info("Receive message {} ".format(message))
        image_size = camera.config.get("cam_resolution", (1920, 1080))
        detections = [
            Detection(
                msg=det,
                frame_id=frame_id,
                cam_id=cam_id,
                video_url=video_url,
                image_size=image_size,
                extra_information=extra_information
            )
            for det in msg_data.detections if det["class_name"] in camera.config["target_class"]
        ]
        camera.update_tracks(
            detections=detections, frame_id=frame_id, video_url=video_url
        )
        # TODO: checks for event return multiple evidence
        event_detections, event_confs, event_types, _ = camera.event_checking(frame_id=frame_id)
        for i in range(len(event_detections)):
        #     all_event_detections += event_detections[i]
            
            if event_detections[i]:
                
                msg = camera.create_event(
                    event_name=cfg.app_name,
                    detections=event_detections[i],
                    event_conf=event_confs[0],
                    frame_id=frame_id,
                    push_time=msg_data.push_time,
                    detection_rule_infos=event_types[i]
                )
                logger.info(
                    "Send Kafka message to {} with track_id {}".format(
                        cfg.kafka_evidence_topic,
                        event_detections[i][0].track_id,
                    )
                )
                await producer_topic.send(value=json.dumps(msg).encode("utf-8"), key=msg_key)
                logger.info(f"DETECTED EVENT {cfg.app_name} at frame {frame_id} cam {cam_id} video {video_url}")
                if cfg.eme_events_collector_url:
                    detected_rule_event = EventsByRuleRequest(
                        event_type=cfg.app_name,
                        # Extract location code (DCBD, DCBN, etc.) in the example: linfox_DCBD-192_168_253_136
                        site=cam_id.split('_')[1].split('-')[0] if '_' in cam_id and '-' in cam_id.split('_')[1] else "Unknown"
                    )
                    post_to_events_by_rule(cfg.eme_events_collector_url, detected_rule_event)
