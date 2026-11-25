-- Frozen attention uses consecutive Q, K, V and O projections per layer.
-- gridX encodes output width in groups of 64 and separates Q, K/V, O and LM.
SELECT v.text AS phase,
       CASE k.gridX WHEN 32 THEN 'Q' WHEN 8 THEN 'K/V'
            WHEN 64 THEN 'O' WHEN 501 THEN 'LM head' ELSE 'unknown' END AS projection,
       k.gridX, k.gridY, k.gridZ, COUNT(*) AS launches,
       ROUND(SUM(k.end-k.start) / 1e6, 4) AS gpu_ms
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds d ON d.id = k.demangledName
JOIN NVTX_EVENTS v ON k.start >= v.start AND k.end <= v.end
WHERE d.value LIKE '%::Projection)0>%' AND v.text IN ('prefill','decode')
GROUP BY v.text, k.gridX, k.gridY, k.gridZ ORDER BY phase, gpu_ms DESC;
