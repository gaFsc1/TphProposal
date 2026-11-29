# 出图与图注（真图阶梯 · 2.7.0）

投标文件里的图分三个来源：**diagram 机械出图**（流程/泳道/矩阵/数据/甘特/分层）、
**用户资料贴图**（证书扫描件、界面截图——走物理附件建节贴图与 render-page，不归本篇）、
**手写网页截图**（真图阶梯第二档，整页架构图这类天花板形态）。本文只讲第一类与第三类
的施工细则与图注编号。

## 图示计划（指引图示列）

指引图示列记法「类型:主题」，类型词表七类（`check_writing --guide` 校验）：
**表、分层、甘特、流程、泳道、矩阵、数据**。架构图用「分层」表达；拓扑图、时序图
不设专用类型（要画时按内容归入流程/分层，或走手写网页截图档）。计划依据＝招标要求
与评分表里「进度计划/组织架构/图表」类倾向＋内容自然需要——**不为丰富而丰富**，
凑数表格与凑数配图评委都反感；真实历史标书的图密度（整本 95～161 张）是行业常态
的参考，不是配额。

## diagram：模型只填类型和内容，工具由脚本选

```bash
python3 tender-docx/scripts/docx_toolkit.py diagram 实施流程.png --kind flow --spec 实施流程.json
```

spec 是一种统一的 JSON（**没有样式字段**——字体字号跟公司版式/内置口径，模型不选
画图工具、不配色）：

| kind | spec 字段 |
|---|---|
| gantt | `{title?, unit?, tasks:[{name,start,end,milestone?}]}` |
| layered | `{title?, layers:[{name, items:[]}]}`（自上而下） |
| flow | `{nodes:[{id,label,type?,lane?}], edges:[{from,to,label?}]}`；`type:"decision"` 是判断框，至少两条出线；`lanes` 被忽略 |
| swimlane | `{lanes:[角色…（≤6）], nodes:[{id,label,lane}], edges}`；横带形态，列按步骤先后自动分层，v1 没有阶段表头 |
| matrix | `{rows?, cols?, x_label?, y_label?, cells:[{r,c,items:[]}]}`（缺省 5×5，左下轻右上重） |
| data | `{chart:"bar"\|"stacked"\|"pie", labels:[], values:[] 或 series:[{name,values:[]}]}` |

路由（脚本查表，模型不用管）：甘特/分层/矩阵/数据/泳道固定 matplotlib；**流程优先
mermaid 自动排版**（退回线、交叉边都由它绕），mermaidx 没装降级 matplotlib 简版
（纵向分层、不排复杂交叉边），连 matplotlib 也没有会退出码 2 指去真图阶梯。
spec 写错（悬空连线、重复 id、判断框单出线、泳道 lane 不在 lanes 里）当场拦，
退出码 2 并**点名是哪个节点**——照报错改 spec 重跑即可。

**纸面字号是硬规则**：出图画布宽恒等于基准版心宽，图内磅数就是纸面磅数（登记了
公司版式按正文字号等比，如正文 10.5 磅 → 图内节点字 7.9 磅）；流程图横竖两个方向
各排一次、自动取纸上字大的。规模太大（纸上高度超一页、或横竖排法字都低于 6 磅）
**不出图**，退出码 2 请把 spec 拆成两张分图（按阶段切两段）——响应方式就是改 spec，
不要加参数绕。

## image 插图与尺寸档位

```bash
python3 tender-docx/scripts/docx_toolkit.py image 节.docx --img 流程.png --caption "实施流程"
```

- diagram 出的图带一份旁车记录（`<图名>.png.diagram.json`，记建议宽度与纸面字号），
  `image` 按它插入——**mermaid 排出来的窄图不会被拉满版心**，纸上字号保持出图时的值；
  普通图片（照片/证书）没有旁车，行为与从前一样满版心居中。
- `--size full|half|small` 手动指定宽度（满版心／1／2／1／3），给出来压过旁车。
- 题注用 `--caption`（挂在 Figure Caption／Table Caption 样式上）；**节文件里题注
  不要手写「图X-Y」前缀**——编号在合册时机械编（见下节）。
- 证件扫描件贴图后跑 `image-scan` 人眼核方向，错向 `image-rotate --index N` 旋转。

## 图注编号（合册时机械编，引用写「见图X-Y」）

```bash
python3 tender-docx/scripts/docx_toolkit.py assemble --work work --number-figures
```

写节时节标题还没有章号、同章多节各编各的必撞号，所以编号放合册收尾：按正文顺序
编「图<章号>-<章内序号>」（图1-1、图1-2、图2-1…），前置区（封面/投标函等）不编号
并点名；重跑合册编号一致。正文交叉引用直接写「见图1-1」——编号在编图号之后才稳定，
所以**收尾必须核对**：`assemble --number-figures` 与 `inspect` 都会对账，悬空引用
（正文引用了不存在的图号）和从未被引用的图题都会点名，照点名改文字或补图。

## 真图阶梯（diagram 与表格都排不下时）

1. **diagram**（上节，matplotlib/mermaid 由脚本选）——流程/泳道/矩阵/数据/甘特/分层。
2. **手写网页截图**：整页系统架构图、多层级带样式的版面——写 HTML/SVG（布局自由度
   最高、中文不依赖本机字体），用宿主的浏览器/截图工具截成 PNG 再 `image` 插入。
   **先跑 `figure-style --out work/图样式.css`**，把这份 CSS 变量整段内联进 HTML 的
   `<style>`——字体字号跟整本一致，多张图风格一致，不自定字体。
3. **表格表达**兜底：层级列+职责列、任务×周次、里程碑行 ◆，并在收尾说明。
   AI 生图仅限封面底图等装饰位且须批注声明；数据图/架构图/资质证书禁用 AI 生图。

## 这一版明说的边界

- mermaid 连线上的标签字号偏小（未解决）；泳道图没有阶段表头列。
- 时序图、拓扑图不进图示词表。
- 出图样式只派生字体字号——图的配色恒为中性灰阶，版式里读不出配色。
- 手写题注（没挂 Figure/Table Caption 样式）不参与编号，也不会进引用对账。
