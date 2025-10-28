from ultralytics import SAM
import cv2

model_sam = SAM("sam2.1_b.pt")

results = model_sam("./segmented_img.png")

results[0].show()  # display to screen

masks = results[0].masks.data  # (N, H, W)
boxes = results[0].boxes.xyxy  # (N, 4)  -> x1, y1, x2, y2
scores = results[0].boxes.conf
box = boxes[6].cpu().numpy()

result_single = model_sam.predict(
    source="./segmented_img.png",
    bboxes=[box],  # box must be list of boxes
    points=None    # no point prompts
)
mask_single = result_single[0].masks.data[0]  # boolean mask of that component

img = cv2.imread("./segmented_img.png")
mask = mask_single.cpu().numpy().astype(bool)
seg = img.copy()
seg[~mask] = 0  # apply mask
cv2.imshow("Segmented Object", seg)
cv2.imwrite("object_segmented.png", seg)
cv2.waitKey(0)