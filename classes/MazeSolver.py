import math
import cv2
import numpy as np
from skimage.morphology import skeletonize
from .ImageProcessor import ImageProcessor


class MazeSolver:
    def __init__(self, captured_frame: np.ndarray):
        self.image_processor = ImageProcessor()
        self.captured_frame = captured_frame
        self.bin_maze = None
        self.bin_path_skeleton = None
        self.real_openings = None
        self.waypoints_coordinates = None

    def solve_maze(self, show: bool = False) -> np.ndarray:
        if show:
            cv2.imshow("Original", self.captured_frame)

        image = self.image_processor.process_image(
            self.captured_frame, kernel_size=(5, 5)
        )
        corners = self.image_processor.find_maze_corners(image)

        if show:
            frame_corners = self.captured_frame.copy()
            cv2.polylines(
                frame_corners,
                [corners.astype(np.int32)],
                isClosed=True,
                color=(0, 0, 255),
                thickness=1,
            )
            cv2.imshow("Corners", frame_corners)

        maze = self.image_processor.rectify_to_rectangle(self.captured_frame, corners)

        original_h, original_w, _ = self.captured_frame.shape
        h, w, _ = maze.shape

        if h < 0.3 * original_h or w < 0.3 * original_w:
            maze = cv2.resize(maze, (2 * w, 2 * h), interpolation=cv2.INTER_NEAREST)

        self.bin_maze = (
            self.image_processor.process_image(maze, kernel_size=(3, 3)) // 255
        )
        if show:
            cv2.imshow("Detected Maze", self.bin_maze * 255)

        self.bin_path_skeleton = skeletonize((self.bin_maze == 0)).astype(np.uint8)
        if show:
            cv2.imshow("Skeleton", self.bin_path_skeleton * 255)

        self.real_openings = self._find_openings()
        openings = self._find_openings_from_skeleton()

        path = self._find_path(openings[0], openings[1])

        waypoints_indices = self._get_waypoints_indices(path)
        self.waypoints_coordinates = (
            [self.real_openings[0]]
            + [path[index] for index in waypoints_indices]
            + [self.real_openings[1]]
        )

        if show:
            path_graph = self._get_path_graph(path)
            cv2.imshow("Path", path_graph)

            path_graph_waypoint = self._get_path_graph_waypoints(path_graph)
            cv2.imshow("Waypoints", path_graph_waypoint)

        return self.waypoints_coordinates

    def _find_openings(self) -> np.ndarray:
        """
        Scan the border of a binary 2D grid and detect openings on all four edges. For each opening,
        compute and return its approximate center coordinate.
        """

        rows, cols = self.bin_maze.shape
        openings = []

        row = self.bin_maze[0]
        j = 0
        while j < cols:
            if row[j] == 0:
                start = j
                while j < cols and row[j] == 0:
                    j += 1
                end = j - 1

                center = (0, (start + end) // 2)
                openings.append(center)

            j += 1

        row = self.bin_maze[rows - 1]
        j = 0
        while j < cols:
            if row[j] == 0:
                start = j
                while j < cols and row[j] == 0:
                    j += 1
                end = j - 1

                center = (rows - 1, (start + end) // 2)
                openings.append(center)

            j += 1

        col = self.bin_maze[:, 0]
        j = 0
        while j < rows:
            if col[j] == 0:
                start = j
                while j < cols and col[j] == 0:
                    j += 1
                end = j - 1

                center = ((start + end) // 2, 0)
                openings.append(center)

            j += 1

        col = self.bin_maze[:, cols - 1]
        j = 0
        while j < rows:
            if col[j] == 0:
                start = j
                while j < cols and col[j] == 0:
                    j += 1
                end = j - 1

                center = ((start + end) // 2, cols - 1)
                openings.append(center)

            j += 1

        return np.array(openings, dtype=np.int32)

    def _find_openings_from_skeleton(self):
        """
        Given approximate opening coordinates detected from the original maze,
        find the closest true path point based on the skeletonized maze.
        """

        skel_points = np.argwhere(self.bin_path_skeleton == 1)

        results = []
        for o_row, o_col in self.real_openings:
            dists = np.sqrt(
                (skel_points[:, 0] - o_row) ** 2 + (skel_points[:, 1] - o_col) ** 2
            )
            closest_idx = np.argmin(dists)
            row, col = skel_points[closest_idx]

            results.append((int(row), int(col)))

        return results

    def _find_path(self, start_point, end_point):
        """
        Find and return a valid path between two points inside a binary grid map.
        """

        numRows, numCols = self.bin_path_skeleton.shape

        start_row, start_col = start_point
        end_row, end_col = end_point

        if (
            self.bin_path_skeleton[start_row][start_col] != 1
            or self.bin_path_skeleton[end_row][end_col] != 1
        ):
            return None

        moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]

        visited = np.zeros_like(self.bin_path_skeleton, dtype=bool)

        stack = [(start_row, start_col, [(start_row, start_col)])]

        while stack:
            row, col, path = stack.pop()

            if visited[row][col]:
                continue

            visited[row][col] = True

            if row == end_row and col == end_col:
                return np.array(path, dtype=np.int32)

            for dr, dc in moves:
                new_row, new_col = row + dr, col + dc

                if (
                    0 <= new_row < numRows
                    and 0 <= new_col < numCols
                    and not visited[new_row][new_col]
                    and self.bin_path_skeleton[new_row][new_col] == 1
                ):
                    stack.append((new_row, new_col, path + [(new_row, new_col)]))

        return None

    def _get_waypoints_indices(self, path: np.ndarray, min_index_gap=5) -> np.ndarray:
        """
        Return a list of indices that represent waypoint positions along the given path.
        A waypoint is detected when the change in direction (turning angle) between two
        consecutive averaged direction vectors exceeds a defined angle threshold.
        """

        ANGLE_THRESHOLD_LOW = 70
        ANGLE_THRESHOLD_HIGH = 110
        DIRECTION_SAMPLE_COUNT = 8

        length = len(path)

        waypoints = []

        last_idx = 0

        for i in range(
            DIRECTION_SAMPLE_COUNT - 1, length - (DIRECTION_SAMPLE_COUNT - 1)
        ):
            pre = path[i - (DIRECTION_SAMPLE_COUNT - 1) : i + 1]
            post = path[i : i + DIRECTION_SAMPLE_COUNT]

            v1 = pre[-1] - pre[0]
            v2 = post[-1] - post[0]

            cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            angle_deg = math.degrees(math.acos(cos_theta))

            if (
                ANGLE_THRESHOLD_LOW <= angle_deg <= ANGLE_THRESHOLD_HIGH
                and (i - last_idx) >= min_index_gap
            ):
                waypoints.append(i)
                last_idx = i

        return waypoints

    def _get_path_graph(self, path: np.ndarray) -> np.ndarray:
        path_graph = np.zeros_like(self.bin_path_skeleton)
        for row, col in path:
            path_graph[row][col] = 255

        return path_graph

    def _get_path_graph_waypoints(self, path_graph: np.ndarray) -> np.ndarray:
        path_with_waypoints = cv2.cvtColor(path_graph, cv2.COLOR_GRAY2BGR)

        for index, (y, x) in enumerate(self.waypoints_coordinates):
            cv2.circle(path_with_waypoints, (x, y), 3, (0, 0, 255), -1)
            cv2.putText(
                path_with_waypoints,
                str(index),
                (x + 4, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        return path_with_waypoints

    def show_process(show: bool = False):
        if show:
            cv2.waitKey(0)
            cv2.destroyAllWindows()
