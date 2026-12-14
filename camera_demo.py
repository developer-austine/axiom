import math
from PIL import Image, ImageDraw

# 1. Setup canvas
WIDTH, HEIGHT = 400, 400
CENTER_X, CENTER_Y = WIDTH // 2, HEIGHT // 2
FOV = 250       # Field of view / scale
DISTANCE = 4    # Camera distance from origin

# 2. Define 3D cube vertices (x, y, z) and edges
vertices = [
    (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
    (-1, -1,  1), (1, -1,  1), (1, 1,  1), (-1, 1,  1)
]

edges = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # Back face
    (4, 5), (5, 6), (6, 7), (7, 4),  # Front face
    (0, 4), (1, 5), (2, 6), (3, 7)   # Connecting edges
]

def rotate_and_project(vertex, angle_x, angle_y):
    x, y, z = vertex

    # Rotate around X-axis
    cos_x, sin_x = math.cos(angle_x), math.sin(angle_x)
    y, z = y * cos_x - z * sin_x, y * sin_x + z * cos_x

    # Rotate around Y-axis
    cos_y, sin_y = math.cos(angle_y), math.sin(angle_y)
    x, z = x * cos_y + z * sin_y, -x * sin_y + z * cos_y

    # Perspective projection to 2D
    factor = FOV / (z + DISTANCE)
    screen_x = int(x * factor + CENTER_X)
    screen_y = int(y * factor + CENTER_Y)
    return (screen_x, screen_y)

# 3. Render frames for an animated GIF
frames = []
for step in range(60):
    img = Image.new("RGB", (WIDTH, HEIGHT), "black")
    draw = ImageDraw.Draw(img)
    
    angle = step * (2 * math.pi / 60)
    projected_points = [rotate_and_project(v, angle, angle * 0.5) for v in vertices]

    for start, end in edges:
        draw.line([projected_points[start], projected_points[end]], fill="cyan", width=2)
    
    frames.append(img)

# Save as animated GIF
frames[0].save("cube_3d.gif", save_all=True, append_images=frames[1:], duration=33, loop=0)
print("Saved cube_3d.gif")
