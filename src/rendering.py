"""Pygame visualization for the delivery environment and watch mode."""

from math import cos, sin
import pygame


class DeliveryRenderer:
    """Draw a map, live vehicle, route, and episode dashboard."""

    CELL = 40
    HEADER = 82
    FOOTER = 100

    def __init__(self, env):
        pygame.display.init()
        pygame.font.init()
        self.env = env
        self.width = env.city_map.width * self.CELL
        self.map_height = env.city_map.height * self.CELL
        self.screen = pygame.display.set_mode((self.width, self.HEADER + self.map_height + self.FOOTER))
        pygame.display.set_caption("Autonomous Delivery | A* + TD3")
        self.font = pygame.font.SysFont("Segoe UI", 17)
        self.title = pygame.font.SysFont("Segoe UI", 24, bold=True)

    def point(self, point):
        return round(point[0] * self.CELL), round(point[1] * self.CELL) + self.HEADER

    def text(self, value, x, y, color=(224, 233, 244), font=None):
        self.screen.blit((font or self.font).render(value, True, color), (x, y))

    def draw(self, mode="Simulation", reward=0.0, total_reward=0.0, status="Driving", paused=False):
        env = self.env
        self.screen.fill((16, 24, 36))
        self.text("AUTONOMOUS DELIVERY", 20, 10, font=self.title)
        self.text(mode.upper(), 20, 43, (106, 195, 249))
        self.text(f"Speed  {env.vehicle.speed:.2f}   |   Steps  {env.steps}/{env.max_steps}", 365, 12)
        self.text(f"Reward  {reward:+.2f}   |   Total  {total_reward:+.2f}", 365, 42)

        for y, row in enumerate(env.city_map.rows):
            for x, cell in enumerate(row):
                rect = pygame.Rect(x * self.CELL, self.HEADER + y * self.CELL, self.CELL, self.CELL)
                if cell == ".":
                    pygame.draw.rect(self.screen, (57, 69, 86), rect)
                    pygame.draw.rect(self.screen, (65, 78, 94), rect, 1)
                elif cell == "X":
                    pygame.draw.rect(self.screen, (57, 69, 86), rect)
                    pygame.draw.rect(self.screen, (217, 104, 72), rect.inflate(-8, -8), border_radius=5)
                    pygame.draw.line(self.screen, (255, 203, 150), rect.topleft, rect.bottomright, 2)
                else:
                    pygame.draw.rect(self.screen, (30, 48, 56), rect)
                    pygame.draw.rect(self.screen, (39, 59, 67), rect.inflate(-3, -3), border_radius=3)

        route = [self.point(p) for p in env.waypoints]
        if len(route) > 1:
            pygame.draw.lines(self.screen, (80, 156, 223), False, route, 3)
        for point in route:
            pygame.draw.circle(self.screen, (128, 190, 245), point, 3)
        pygame.draw.circle(self.screen, (160, 177, 199), route[0], 11, 2)
        pygame.draw.circle(self.screen, (75, 224, 161), self.point(env.goal), round(env.zone_radius * self.CELL), 3)
        pygame.draw.circle(self.screen, (255, 213, 88), self.point(env.waypoint), 7, 2)

        car = env.vehicle
        cx, cy = self.point(car.position)
        forward = (cos(car.heading), sin(car.heading))
        side = (-forward[1], forward[0])
        shape = [(round(cx + a * forward[0] + b * side[0]), round(cy + a * forward[1] + b * side[1]))
                 for a, b in ((10, 0), (4, 6), (-7, 6), (-7, -6), (4, -6))]
        pygame.draw.polygon(self.screen, (244, 247, 255), shape)
        pygame.draw.line(self.screen, (255, 213, 88), (cx, cy), (round(cx + 17 * forward[0]), round(cy + 17 * forward[1])), 2)

        bottom = self.HEADER + self.map_height
        status_color = (75, 224, 161) if status == "Success" else (255, 213, 88)
        self.text("Paused" if paused else status, 20, bottom + 5, status_color, self.title)
        self.text("Blue: route   Yellow: next waypoint   Green: delivery   Orange: obstacle", 20, bottom + 34)
        self.text("W accelerate   S brake   A/D steer   SPACE full brake   P pause   R restart   ESC quit", 20, bottom + 62)
        pygame.display.flip()

    def close(self):
        pygame.display.quit()
        pygame.font.quit()
