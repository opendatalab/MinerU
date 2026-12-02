# 文档维护

## 目录与发布边界

| 目录 | 用途 | GitHub Pages |
|---|---|---|
| `en/`、`zh/` | 双语安装、使用与公开接口参考 | 发布，进入搜索 |
| `next/` | 现行开发规范、模块边界、ADR 与待办；保留目录名以稳定既有链接 | 发布，通过开发参考页访问 |
| `native-async-analysis.md` | 原生异步运行时说明 | 发布，通过开发参考页访问 |
| `archive/` | 历史设计、迁移、验收、性能证据及旧平台／第三方教程 | 不发布正文，不进入搜索 |
| `proposals/` | 未采纳或尚未实现的接口草案 | 不发布正文，不进入搜索 |

用户文档从 `en/index.md` 和 `zh/index.md` 进入；开发文档从 `next/README.md` 进入。
Middle JSON 现行规范只在 `next/middle-json/` 维护；官方用户文档引用该规范，不另建一套 schema。
首次 HTTP 请求的可下载示例在 `usage/http_api.md`。Tasks、file-parse 与版本迁移的公开契约在双语用户文档维护。
WebUI 操作、Router 部署分别在 `usage/webui.md` 和 `deployment/router.md`，开发文档链接到对应的公开说明。

## 编辑规则

- 同一主题只设一个目录首页。不要同时新增 `topic.md` 与 `topic/README.md`，两者会生成相同网址。
- 面向用户的行为修改同步中英文；代码路径、示例字段和默认值应从当前实现核对。
- 中文小节被跨页引用时使用显式、稳定的英文锚点，如 `{#tier-selection}`。
- 归档记录保留当时的版本、失败和测试数据；尚未解决的问题迁入 `next/backlog.md`，不把历史结果改写成当前验收。
- 页面迁移后更新源文件链接，在 `_redirects.json` 登记旧地址。双语目的页写作 `en/...` 时沿用访问者的语言；固定指向中文原文时使用 `zh/...`。构建为旧页面生成无索引跳转；历史 JSON/PDF 附件的旧下载地址仍返回原字节。
- 归档或提案的站内入口使用 GitHub 源文件链接。截图随使用它的教程保留，不按目录年龄批量删除。

## 验证

### 仓库统计发布

- `Docs` 工作流每 3 小时更新一次 `gh-pages/repo-stats.json`（UTC 0、3、6、9、12、15、18、21 时的第 17 分钟），也支持从 `master` 手动运行。
  定时任务只提交这个 JSON，数据不变时跳过提交；不会回写 `master` 或重新构建文档。
- API 读取使用 Actions 的只读 `GITHUB_TOKEN`，发布沿用 `RELEASE_TOKEN`；后者的推送才能触发分支式 Pages 发布。
- 正常文档发布和统计更新共用 `docs-gh-pages` 排队锁。正常发布在锁内读取上次统计、刷新 JSON 并将快照嵌入 HTML，
  避免全量部署删除缓存。首次发布没有旧快照且 GitHub 不可用时发布失败；已有有效快照时记录警告并继续文档发布。
- 定时请求失败会使任务失败，并保留已发布数据。`updated_at` 表示当前统计快照生成时间，内容未变化时保持不变。
- 浏览器先展示页面内嵌或本地保存的有效快照，再读取同站 JSON；成功结果缓存一小时，失败不清空已有统计。
  中英文、深层页面和移动导航共用同一个根目录 JSON，浏览器不再请求 GitHub API。
- 普通本地构建不访问 GitHub；需要验证完整发布产物时，在构建后运行：

```bash
python scripts/ci/docs_repo_stats.py site/repo-stats.json --embed-site site
```

### 文档检查

```bash
uv pip install -r docs/requirements.txt
python -m mkdocs build --strict
python docs/_hooks/check_site.py site
```

失效的本地文件或锚点会导致严格构建失败。归档与提案不参与现行页面构建；检查搜索索引时也不应出现它们的正文。

`docs/plans/` 与 `docs/superpowers/` 已删除，旧内容分别保存在 `archive/plans/` 与 `archive/superpowers/`。不要重新建立现行计划的第二个目录。

ADR 保留决策背景，不作为当前源码路径清单。现行接口说明不得依赖历史报告或未实施提案；需要继续实施的产品事项只进入 `next/backlog.md`。
