import json
from typing import List, Dict, Tuple, Union
from utils.io import read_file, save_json
from models.llm_bot import LLMBot
from langchain_core.messages import HumanMessage, SystemMessage
from utils.logger import logger
from langchain_core.messages import AIMessage
import json_repair
import hashlib

logger.is_debug(True)
class CaseGen():

    def __init__(self, llm_bot):
        # 在此设置调用的模型
        # 读取 sp1, sp2, sp3
        self.sp1 = read_file("sp/summary.txt")
        self.sp2 = read_file("sp/case_gen.txt")
        self.sp3 = read_file("sp/dedup.txt")
        
        self.summary_bot = llm_bot
        self.case_gen_bot = llm_bot
        self.dedup_bot = llm_bot


    def prd_parse(self, prd_file_path) -> Tuple[str, List[str]]:
        """ 读取文本类型的 prd
        """
        prd_text = read_file(prd_file_path)
        sp1_formatted = self.sp1.format(document=prd_text)

        result = self.summary_bot(sp = sp1_formatted)
        # 如果返回的是 AIMessage 类型，提取 content 属性
        if isinstance(result, AIMessage):
            result = result.content  # 获取实际的响应内容

        # logger.debug(result)
        # TODO result 是一个文本类型的代码， 此处需要编写解析逻辑
        save_json(data=result, filename="data/tmp/summary.json")
        # 假设返回是 JSON 格式的文本
        try:
            response = json.loads(result)  # 将返回的字符串解析为 JSON
            global_context = response.get("response", "No summary found.")
            function_points = response.get("function_points", [])
        except json.JSONDecodeError:
            global_context = "Error: Unable to parse the response."
            function_points = []
        logger.debug(global_context)
        logger.debug(function_points)
        return global_context, function_points

    def _invoke_llm(self, sp: str, hp: str) -> str:
        """封装 LLM 调用，统一拿到纯文本内容"""
        res = self.case_gen_bot(sp=sp, hp=hp)
        if isinstance(res, AIMessage):
            return res.content or ""
        # 某些情况下模型可能直接返回字符串
        if isinstance(res, str):
            return res
        # 兜底转成字符串
        return str(res)

    def _parse_json_safely(self, text: str) -> dict:
        """优先用 json_repair 修补，否则常规 loads；容忍代码块包裹"""
        if not text:
            return {}
        # 去掉可能的 ```json ... ``` 包裹
        t = text.strip()
        if t.startswith("```"):
            # 粗暴去围栏
            t = t.strip("`")
            # 移除首行可能的json标识
            if "\n" in t:
                t = "\n".join(t.split("\n")[1:])
        # 首选 json_repair
        if json_repair:
            try:
                return json_repair.loads(t)
            except Exception as e:
                logger.debug(f"json_repair 解析失败: {e}")
        # 退回标准 json
        try:
            return json.loads(t)
        except Exception as e:
            logger.debug(f"json.loads 解析失败: {e}; 原文片段: {t[:300]}")
            return {}
    
    def _normalize_case(self, obj: dict) -> dict:
        """补齐并规范化单条用例结构"""
        return {
            "用例标题": obj.get("用例标题") or obj.get("title") or "未命名用例",
            "前提条件": obj.get("前提条件") or obj.get("preconditions") or "无",
            "执行步骤": obj.get("执行步骤") or obj.get("steps") or "1）执行；2）检查；",
            "预期结果": obj.get("预期结果") or obj.get("expected") or "符合SKU计算逻辑与定价规则"
        }

    def make_cases(self, function_points: str, global_context: str = None) -> List[Dict]:
        """
        循环功能点列表，以【业务背景 + 单个功能点】作为输入，让模型按 sp2 生成用例（JSON）。
        返回标准化后的用例列表（每条 dict 含四个关键字段）。
        """
        if global_context is None:
            global_context = "无特殊说明"

        cases: List[Dict] = []

        for idx, fp in enumerate(function_points, 1):
            # 兼容功能点既可能是字符串，也可能是 {dimension, description} 结构
            if isinstance(fp, dict):
                dim = fp.get("dimension") or fp.get("name") or "未命名维度"
                desc = fp.get("description") or ""
                fp_repr = f"{dim}：{desc}" if desc else dim
            else:
                fp_repr = str(fp)

            # 组装 Human Prompt：只放变量内容；System Prompt 使用 self.sp2
            prompt_parts = {
                "业务背景": global_context,
                "功能点": fp_repr
            }
            hp = json.dumps(prompt_parts, ensure_ascii=False, indent=2)

            # 调模型
            raw = self._invoke_llm(sp=self.sp2, hp=hp)

            # 解析 JSON；容忍单条或数组返回
            parsed = self._parse_json_safely(raw)
            if isinstance(parsed, dict):
                cases.append(self._normalize_case(parsed))
            elif isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        cases.append(self._normalize_case(item))
                    else:
                        # 模型偶尔返回字符串，尽力包一条
                        cases.append(self._normalize_case({"用例标题": f"用例{idx}", "执行步骤": str(item)}))
            else:
                # 解析失败兜底
                logger.debug(f"功能点[{fp_repr}] 返回不可解析内容，已用兜底用例。原文片段: {raw[:200]}")
                cases.append(self._normalize_case({"用例标题": f"用例{idx}", "执行步骤": "按照文档流程执行"}))

        # logger.debug(cases)
        save_json(data=cases, filename="data/tmp/cases.json")
        return cases


    def dedup(self, cases: List[Dict]) -> List[Dict]:
        """
        对获取的用例列表进行去重。
        基于：用例标题 + 前提条件 + 执行步骤 + 预期结果进行唯一标识符生成。
        """
        seen = set()  # 用于记录已见的唯一标识符
        unique_cases = []  # 用于存储去重后的用例

        for case in cases:
            # 生成一个唯一标识符：将四个字段拼接成字符串
            case_key = f"{case.get('用例标题', '')} | {case.get('前提条件', '')} | {case.get('执行步骤', '')} | {case.get('预期结果', '')}"
            
            # 使用 hashlib 生成该标识符的哈希值
            case_hash = hashlib.md5(case_key.encode('utf-8')).hexdigest()

            # 如果该哈希值没有出现过，说明是唯一的
            if case_hash not in seen:
                seen.add(case_hash)  # 添加到已见集合中
                unique_cases.append(case)  # 保留该用例
            else:
                # 已经存在，跳过该用例
                logger.debug(f"重复用例被忽略: {case_key}")
        logger.debug(unique_cases)
        save_json(data=cases, filename="data/tmp/unique_cases.json")
        return unique_cases


    # 其中，涉及模型调用的每个环节都有可能会出现错误，
    # 因此我们需要的增加一些 try-catch 进行异常处理，此处需要使用 json_repair 这个三方库
    # 来对模型输出的文本型 json 进行一个修复
    
    def __call__(self, prd_text):
        global_context, function_points = self.prd_parse(prd_text)
        cases = self.make_cases(function_points, global_context)
        cases = self.dedup(cases)

        return cases 
    
if __name__ == "__main__":
    LOCAL_LLM = "llama3.2:3b-instruct-fp16"
    llm_bot = LLMBot(model=LOCAL_LLM, temperature=0, format="json")
    Genbot = CaseGen(llm_bot)
    global_context, function_points = Genbot.prd_parse(prd_file_path = "./data/12306 PRD.md")
    cases = Genbot.make_cases(function_points, global_context)


