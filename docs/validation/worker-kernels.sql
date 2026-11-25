-- One row per phase and activity family. All times are milliseconds.
WITH phase AS (
  SELECT text AS name, start, end FROM NVTX_EVENTS
  WHERE text IN ('prefill', 'decode') AND end IS NOT NULL
), activity AS (
  SELECT k.start, k.end, 'All GPU kernels' AS label FROM CUPTI_ACTIVITY_KIND_KERNEL k
  UNION ALL
  SELECT k.start, k.end,
    CASE WHEN d.value LIKE '%::Projection)0>%' THEN 'Dense projection'
         WHEN d.value LIKE '%::Projection)1>%' THEN 'Expert gate/up projection'
         WHEN d.value LIKE '%::Projection)2>%' THEN 'Expert down projection'
         ELSE s.value END
  FROM CUPTI_ACTIVITY_KIND_KERNEL k
  JOIN StringIds s ON k.shortName = s.id JOIN StringIds d ON k.demangledName = d.id
  UNION ALL
  SELECT start, end, 'Device-to-host copy' FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = 2
  UNION ALL
  SELECT r.start, r.end, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id
  WHERE s.value LIKE 'cudaGraphLaunch%' OR s.value LIKE 'cudaGraphInstantiate%'
), summary AS (
  SELECT p.name, a.label, COUNT(*) AS calls, SUM(a.end - a.start) AS ns
  FROM phase p JOIN activity a ON a.start >= p.start AND a.end <= p.end GROUP BY p.name, a.label
  UNION ALL
  SELECT name, 'Forward wall', COUNT(*), SUM(end - start) FROM phase GROUP BY name
)
SELECT name, label, calls, ROUND(ns / 1e6, 3) AS ms FROM summary ORDER BY name, ms DESC;
