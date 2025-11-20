import cv2
import numpy as np
from .ImageProcessor import ImageProcessor


class Camera:
    def __init__(self, camera_index: int):
        self.camera_index = camera_index
        self.image_processor = None

    def open(self):
        self.cap = cv2.VideoCapture(self.camera_index)
        self.image_processor = ImageProcessor()

    def preview_and_capture(self) -> np.ndarray | None:
        if not self.cap:
            RuntimeError("Camera is not opened.")

        last_frame = None

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            image = self.image_processor.process_image(frame, kernel_size=(7, 7))
            corners = self.image_processor.find_maze_corners(image)

            if len(corners) == 4:
                frame_border = frame.copy()
                cv2.polylines(
                    frame_border,
                    [corners.astype(np.int32)],
                    isClosed=True,
                    color=(0, 0, 255),
                    thickness=2,
                )
                cv2.imshow("Camera", frame_border)
            else:
                cv2.imshow("Camera", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                last_frame = frame.copy()
                break

        return last_frame

    def close(self):
        if not self.cap:
            RuntimeError("Camera is not open yet.")

        self.cap.release()
        cv2.destroyAllWindows()
