import os

def outputenvironmentvariables():
    with open("environmentvariables.txt", "w") as file:
        for key, value in os.environ.items():
            file.write(f"{key}: {value}\n")