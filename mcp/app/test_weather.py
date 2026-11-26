from app.mcp.server import get_weather

result = get_weather(
    latitude=25.2048,
    longitude=55.2708
)

print(result)