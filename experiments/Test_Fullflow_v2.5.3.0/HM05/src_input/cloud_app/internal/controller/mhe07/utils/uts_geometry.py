import numpy as np

def check_point_in_polygon(point, polygon):
    if type(polygon) is np.ndarray:
        polygon = polygon.tolist()

    n = len(polygon) # Number of points in the polygon
    count = 0
    x = point[0]
    y = point[1]

    for i in range(n - 1):
        f_point = polygon[i]
        s_point = polygon[i + 1]

        x1 = f_point[0]
        y1 = f_point[1]
        x2 = s_point[0]
        y2 = s_point[1]

        if ((y < y1) != (y < y2)) and (x < ((x2 - x1) * (y - y1) / (y2 - y1) + x1)):
            count += 1

    return (False if count % 2 == 0 else True)