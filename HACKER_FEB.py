import time
import math
import numpy as np
import pygame
from numba import njit, prange

@njit(fastmath=True)
def shader(x, y, t):
    r = math.sin(x * 10 + t) * 0.5 + 0.5
    g = math.sin(y * 10 - t) * 0.5 + 0.5
    b = math.sin((x + y) * 10 + t * 2) * 0.5 + 0.5
    
    return r, g, b
@njit(parallel=True, fastmath=True)
def draw(width, height, t):
    pixels = np.empty((width, height, 3), dtype=np.uint8)
    for x in prange(width):
        for y in range(height):
            r, g, b = shader(x / width, y / height, t)
            pixels[x, y, 0] = max(0, min(255, int(r * 255)))
            pixels[x, y, 1] = max(0, min(255, int(g * 255)))
            pixels[x, y, 2] = max(0, min(255, int(b * 255)))
            
    return pixels

def main():
    pygame.init()
    width, height = 512, 512  
    
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Live Shader Viewer")
    
    clock = pygame.time.Clock()
    start_time = time.time()

    print("Рендер запущен. Закройте окно, чтобы остановить.")

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        t = time.time() - start_time
        pixels = draw(width, height, t)
        pygame.surfarray.blit_array(screen, pixels)
        pygame.display.flip()
        clock.tick(60)
        pygame.display.set_caption(f"Shader Viewer | FPS: {int(clock.get_fps())}")

    pygame.quit()

if __name__ == "__main__":
    main()