# 贡献指南

感谢你对 DT-FL 项目的关注。

## 1. 提交前检查

- 确保代码可运行（至少通过 `python scripts/validate_3x20.py`）。
- 新功能尽量附带必要说明或文档更新。
- 避免提交训练结果目录（`train_results_*`）。

## 2. 分支与提交建议

- 使用功能分支：`feature/xxx`、`fix/xxx`、`docs/xxx`。
- 提交信息建议清晰描述改动目的，例如：
  - `fix(env): stabilize episode reset logic`
  - `docs: update README experiment section`

## 3. Pull Request 规范

- 在 PR 描述中写明：
  - 改动背景
  - 主要改动点
  - 验证方式
  - 潜在影响范围
- 若改动算法行为，请附关键指标前后对比。

## 4. 代码风格建议

- 保持命名清晰，尽量减少魔法数字。
- 复杂逻辑请补充简短注释。
- 对外接口或关键类建议保留/补充 docstring。

## 5. 问题反馈

请优先通过 Issue 反馈，建议包含：

- 运行环境（Python 版本、OS、依赖版本）
- 复现步骤
- 报错日志或截图
- 期望结果与实际结果
