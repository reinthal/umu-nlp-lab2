from utils.integrations import get_env_var
from utils.io_functions import get_ip
from utils.my_math import some_function


def main():
    print("Hello from datadrivet-template!")
    print(f"Do math: {some_function(1)}")
    your_ip = get_ip()
    print(f"Your IP is: {your_ip}")
    pw = get_env_var("SECRET_PASSWORD")
    print(f"Secret password: {pw[:3]}...")


if __name__ == "__main__":
    main()
