import cv2
import numpy as np


class ImageProcessor:
    def process_image(
        self, image: np.ndarray, blur_size=(3, 3), kernel_size=(3, 3)
    ) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, blur_size, 0)
        bin_img = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
        )

        kernel = np.ones(kernel_size, np.uint8)
        bin_closed = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel, iterations=10)

        return bin_closed

    def _order_corners(self, corners: np.ndarray) -> np.ndarray:
        corners = corners.reshape(-1, 2).astype(np.float32)

        s = corners.sum(axis=1)
        d = np.diff(corners, axis=1).flatten()

        tl = corners[np.argmin(s)]
        br = corners[np.argmax(s)]
        tr = corners[np.argmin(d)]
        bl = corners[np.argmax(d)]

        return np.array([tl, tr, br, bl], dtype=np.float32)

    def find_maze_corners(self, bin_img: np.ndarray) -> np.ndarray:
        contours, _ = cv2.findContours(
            bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        h, w = bin_img.shape

        target_contours = []
        for i, contour in enumerate(contours):
            approx = cv2.approxPolyDP(
                contour, 0.02 * cv2.arcLength(contour, True), True
            )
            if len(approx) == 4 and cv2.contourArea(contour) > 0.05 * h * w:
                target_contours.append(contour)

        if not target_contours:
            return []

        all_pts = np.vstack(target_contours)

        hull = cv2.convexHull(all_pts)
        length = cv2.arcLength(hull, True)
        corners = cv2.approxPolyDP(hull, 0.02 * length, True)

        return self._order_corners(corners)

    def rectify_to_rectangle(
        self, image: np.ndarray, target_corners: np.ndarray
    ) -> np.ndarray:
        """
        Warp a skewed or perspective-distorted region into a flat and front-view rectangle.
        """

        def euclid(a, b):
            return np.linalg.norm(a - b)

        tl, tr, br, bl = target_corners

        width_top = euclid(tr, tl)
        width_bottom = euclid(br, bl)
        height_left = euclid(bl, tl)
        height_right = euclid(br, tr)

        dst_width = int(max(width_top, width_bottom))
        dst_height = int(max(height_left, height_right))

        dst = np.array(
            [
                [0, 0],
                [dst_width - 1, 0],
                [dst_width - 1, dst_height - 1],
                [0, dst_height - 1],
            ],
            dtype=np.float32,
        )

        M = cv2.getPerspectiveTransform(target_corners.astype(np.float32), dst)
        warped = cv2.warpPerspective(image, M, (dst_width, dst_height))

        return warped
