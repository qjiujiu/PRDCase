from utils.logger import logger
import json

def read_file(file_path: str) -> str:
    """
    读取指定路径的 system prompt 文件，并返回文件内容。

    参数:
    file_path (str): system prompt 文件的路径

    返回:
    str: 文件内容（即 system prompt）
    """
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        print(f"Error: The file at {file_path} was not found.")
        return ""
    except Exception as e:
        print(f"Error reading the file at {file_path}: {e}")
        return ""
    
def save_json(data, filename: str):
    """将数据保存为 JSON 文件"""
    try:
        # 打开文件，如果文件不存在则创建
        with open(filename, "w", encoding="utf-8") as json_file:
            # 将内容写入文件
            json.dump(data, json_file, ensure_ascii=False, indent=4)
        logger.info(f"Successfully saved result to {filename}")
    except Exception as e:
        logger.error(f"Error saving JSON to file: {e}")
