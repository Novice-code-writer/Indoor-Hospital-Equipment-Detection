# 返修输入与参数

完整对应见[根README](../../README.md)。

| 路径 | 内容 |
|---|---|
| `configs/area_weighting.json` | 权重数值分析参数 |
| `imported/` | 既有分支来源CSV快照 |
| `table_sources/` | 阶段、HOTA、边界与配对区间输入 |
| `source_snapshots/` | 历史源码快照，非活动实现 |
| `code_layout.json` | 旧代码名到当前功能文件映射 |
| `directory_migration.json` | 旧根目录到当前位置映射 |

原数据训练名单仍位于`experiments/data/hospital58_half_seed42`，相对路径从项目根目录解析。原分支记录位于`outputs/revision/records`，来源表和图片位于`outputs/revision/materials`。
