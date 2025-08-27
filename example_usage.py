from rewoo_agent import app
import os

# Example usage
task = "What is the exact hometown of the 2024 Men's Australian Open winner?"
print(f"Task: {task}")

# Run the ReWOO agent
try:
    for s in app.stream({"task": task}):
        print(s)
        print("---")
    print("Final result:")
except Exception as e:
    print(f"Error occurred: {e}")
    import traceback
    traceback.print_exc()
