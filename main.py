import argparse
from classes.Camera import Camera
from classes.MazeSolver import MazeSolver

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show intermediate results",
    )
    args = parser.parse_args()

    camera = Camera(camera_index=0)
    camera.open()
    last_frame = camera.preview_and_capture()
    camera.close()

    maze_solver = MazeSolver(last_frame)
    waypoints_coordinates = maze_solver.solve_maze(show=args.show)

    print(waypoints_coordinates)

    if args.show:
        maze_solver.show_process()
