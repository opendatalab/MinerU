-- 冻结批次随完成状态一同登记计划摘要，两份附件同时丢失后仍可识别。
ALTER TABLE parses ADD COLUMN pagination_plan_sha256 TEXT;
