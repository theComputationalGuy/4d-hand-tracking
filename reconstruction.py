import open3d as o3d
import numpy as np
import cv2
from ultralytics import SAM
import matplotlib.pyplot as plt

def create_point_cloud_from_data(rgb_image, depth_map, K):
    """Generates a point cloud from RGB-D data arrays."""
    height, width, _ = rgb_image.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    # Create a meshgrid of pixel coordinates
    u, v = np.meshgrid(np.arange(width), np.arange(height))

    # Unproject 2D pixels to 3D points
    Z = depth_map
    X = (u - cx) * Z / fx
    Y = -(v - cy) * Z / fy  # Invert Y for correct visualization orientation

    points_3d = np.stack((X, Y, Z), axis=-1)
    
    # Reshape points and colors for Open3D
    points = points_3d.reshape(-1, 3)
    colors = rgb_image.reshape(-1, 3) / 255.0
    
    # Filter out points with zero depth (invalid readings)
    valid_indices = points[:, 2] > 0
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[valid_indices])
    pcd.colors = o3d.utility.Vector3dVector(colors[valid_indices])

    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pcd = pcd.select_by_index(ind)

    output_filename = "output.ply"
    o3d.io.write_point_cloud(output_filename, pcd)
    print(f"Point cloud saved to '{output_filename}'") 
    
    return pcd


def reconstruct_and_3d_boxes(rgb_image, depth_map, K):
    """
    Performs 2D detection with YOLOv8 on the input image and projects 
    bounding boxes into 3D using the depth map.

    Args:
        rgb_image (np.ndarray): The loaded RGB image (H, W, 3).
        depth_map (np.ndarray): The loaded depth map (H, W).
        K (np.ndarray): The 3x3 camera intrinsic matrix.
    """
    
    # --- 1. Load YOLOv8 Model ---
    # This will download yolov8n.pt on the first run
    model = SAM('sam2.1_b.pt') 
    
    # --- 2. Perform 2D Object Detection --- 🎯
    # The input image for YOLO should be in BGR format for drawing later
    rgb_image_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    results = model(rgb_image, conf=0.5) # Run inference on the RGB image
    
    # --- 3. Create 3D Bounding Boxes and Visualize ---
    pcd = create_point_cloud_from_data(rgb_image, depth_map, K)
    geometries_to_draw = [pcd]
    
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    
    # Get class names and a color map
    # class_names = model.names
    # colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(class_names)))

    # Process each detected object
    for box in results[0].boxes:
        # Get 2D box coordinates
        x1, y1, x2, y2 = [int(val) for val in box.xyxy[0]]
        x, y, w, h = x1, y1, x2 - x1, y2 - y1
        
        # Crop depth map to the bounding box region
        depth_crop = depth_map[y:y+h, x:x+w]
        
        # Find min/max depth in the cropped region, ignoring invalid zero-depth pixels
        valid_depths = depth_crop[depth_crop > 0]
        if valid_depths.size == 0:
            continue # Skip if no valid depth data is found for this object
        
        min_depth, max_depth = np.min(valid_depths), np.max(valid_depths)

        # Unproject the 8 corners of the 3D bounding box
        corners_3d = []
        for u_corner in [x1, x2]:
            for v_corner in [y1, y2]:
                for z_depth in [min_depth, max_depth]:
                    x_3d = (u_corner - cx) * z_depth / fx
                    y_3d = -(v_corner - cy) * z_depth / fy
                    corners_3d.append([x_3d, y_3d, z_depth])

        # Define the 12 lines (edges) that form the box
        lines = [[0,1], [0,2], [1,3], [2,3], [4,5], [4,6], [5,7], [6,7], [0,4], [1,5], [2,6], [3,7]]
        
        # Create an Open3D LineSet object for the bounding box
        line_set = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(np.array(corners_3d)),
            lines=o3d.utility.Vector2iVector(lines),
        )
        
        # Assign color based on the object's class ID
        class_id = int(box.cls[0])
        # box_color = colors[class_id][:3]
        line_set.paint_uniform_color([1,0,0])
        geometries_to_draw.append(line_set)
        
        # Draw the 2D box and label on the BGR image for display
        # label = f"{class_names[class_id]}: {box.conf[0]:.2f}"
        cv2.rectangle(rgb_image_bgr, (x, y), (x+w, y+h), [c*255 for c in [1,0,0]], 2)
        cv2.putText(rgb_image_bgr, "", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, [c*255 for c in [1,0,0]], 2)

    # --- 4. Display Results ---
    print("Displaying 3D point cloud with YOLOv8 bounding boxes. Close the window to continue.")
    o3d.visualization.draw_geometries(geometries_to_draw)
    
    print("Displaying 2D image with detected boxes.")
    cv2.imshow("2D Detections (YOLOv8)", rgb_image_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    # --- Use your specific data loading method ---
    try:
        K = np.load(r"D:\Datasets\HOI4D\camera_params\camera_params\ZY20210800001\intrin.npy")
        # Load the image and convert it from BGR (OpenCV's default) to RGB
        # rgb_image = cv2.cvtColor(cv2.imread("./rgb/rgb_50.png"), cv2.COLOR_BGR2RGB)
        depth_map = np.load("./depth/depth_50.npy")
        rgb_image = cv2.cvtColor(cv2.imread("segmented_img.png"), cv2.COLOR_BGR2RGB)

        # Call the main function with the loaded data
        reconstruct_and_3d_boxes(rgb_image, depth_map, K)

    except FileNotFoundError as e:
        print(f"Error: Could not find a required file. Please check your paths.")
        print(e)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

