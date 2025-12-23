from sklearn.cluster import DBSCAN
import numpy as np

def calculate_avg_height(person_tracks):
    height_list = []
    for track in person_tracks:
        det = track.detections[-1]
        x1,y1,x2,y2 = det.bbox
        height_list.append(y2-y1)
    avg_height = np.mean(height_list)
    return avg_height

def filter_overlapped_tracks(tracked_people, threshold=0.8):
    """
    Filter out tracks that was missed of the same detections but haven't been removed during the track update function

    Parameters:
    tracked_people: list of Track
    threshold: iou threshold to be considered an overlap

    Returns:
    list of Track: list of tracks that aren't of the same detections
    """
    bboxes_ids = [(person.detections[-1].bbox, person.track_id) for person in tracked_people]
    i = 0
    while i < len(bboxes_ids):
        current_bbox, current_id = bboxes_ids[i]
        j = i + 1
        while j < len(bboxes_ids):
            bbox, track_id = bboxes_ids[j]
            if iou(current_bbox, bbox) > threshold:
                if track_id > current_id:
                    current_bbox, current_id = bbox, track_id
                    bboxes_ids[i] = (current_bbox, current_id)
                bboxes_ids.pop(j)
            else:
                j += 1
        i += 1
    filtered_ids = [bbox_id[1] for bbox_id in bboxes_ids]
    filtered_tracks = [person for person in tracked_people if person.track_id in filtered_ids]
    return filtered_tracks


def are_bboxes_forming_crowd(tracked_people, min_num_people, max_distance, min_samples=2):
    """
    Check if a crowd of X people has formed based on bounding boxes with a specified maximum distance,
    using the coordinates of the bounding boxes.

    Parameters:
    bboxes (list of tuple): List of bounding boxes where each bbox is represented as (x1, y1, x2, y2)
    min_num_people (int): Number of people to consider as a crowd
    max_distance (float): Maximum distance between bounding box coordinates to be considered as a crowd
    min_samples (int): The number of samples (or total weight) in a neighborhood for a point to be considered as a core point. 

    Returns:
    cluster_list ( List[(Track, cluster_label)]): List of Track and its equivalent label
    cluster_count ( Dict{cluster_label : track_count}): Dict of cluster label and its count
    """

    # filtered_tracks = filter_overlapped_tracks(tracked_people)
    filtered_tracks = tracked_people

    people_dets = [ track.detections[-1] for track in filtered_tracks]

    bboxes = [det.bbox for det in people_dets]
    if len(bboxes) < min_num_people:
        return None, None
    
    bbox_array = np.array(bboxes)
    
    # Apply DBSCAN clustering
    clustering = DBSCAN(eps=max_distance, min_samples=min_samples).fit(bbox_array)
    
    labels = clustering.labels_

    unique_labels, counts = np.unique(labels, return_counts=True)
    cluster_counts = dict(zip(unique_labels, counts))
    for count in counts:
        if count >= min_num_people:
            return_list = list(zip(filtered_tracks,labels))
            return return_list,cluster_counts

    return None, None