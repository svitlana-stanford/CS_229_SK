CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.selector_action_family_semibroad_v2` AS

-- Versioned 6-class semibroad action-family proposal built on top of the canonical
-- 17-family selector taxonomy in eth_ml.selector_action_family.
--
-- Purpose:
--   Follow-up replacement for semibroad_v1 after GRU evaluation showed that
--   bridge_crosschain and portfolio_ops were the weakest learned classes.
--
-- Semibroad taxonomy:
--   0  unknown_opaque   fallback/admin/callback/residual + structural opaque
--                       + dropped portfolio-management actions
--   1  value_transfer   token/native movement
--   2  authorization    approvals / permits / operator grants
--   3  swap_trade       swap / routing / trade execution
--   4  nft              NFT transfer + lifecycle
--   5  meta_execution   multicall / account abstraction / generic execution
--                       + bridge / cross-chain routed calls
--
-- Structural overrides expected downstream:
--   native_transfer         (14) -> value_transfer   (1)
--   contract_empty_calldata (15) -> unknown_opaque  (0)
--   eoa_data                (16) -> unknown_opaque  (0)

WITH source AS (
  SELECT
    selector,
    name,
    action_family_id AS source_action_family_id,
    CASE action_family_id
      WHEN 0 THEN 'unknown'
      WHEN 1 THEN 'transfer'
      WHEN 2 THEN 'approval'
      WHEN 3 THEN 'swap'
      WHEN 4 THEN 'bridge'
      WHEN 5 THEN 'lending'
      WHEN 6 THEN 'wrap'
      WHEN 7 THEN 'multicall'
      WHEN 8 THEN 'nft_transfer'
      WHEN 9 THEN 'nft_mint'
      WHEN 10 THEN 'liquidity'
      WHEN 11 THEN 'staking'
      WHEN 12 THEN 'account_abstraction'
      WHEN 13 THEN 'router_generic'
      WHEN 14 THEN 'native_transfer'
      WHEN 15 THEN 'contract_empty_calldata'
      WHEN 16 THEN 'eoa_data'
      ELSE 'unknown'
    END AS source_action_family_name,
    version
  FROM `project-86010ad2-aca7-4880-9f2.eth_ml.selector_action_family`
),
remapped AS (
  SELECT
    selector,
    name,
    source_action_family_id,
    source_action_family_name,
    CASE
      WHEN source_action_family_id IN (0, 5, 6, 10, 11, 15, 16) THEN 0
      WHEN source_action_family_id IN (1, 14) THEN 1
      WHEN source_action_family_id = 2 THEN 2
      WHEN source_action_family_id = 3 THEN 3
      WHEN source_action_family_id IN (8, 9) THEN 4
      WHEN source_action_family_id IN (4, 7, 12, 13) THEN 5
      ELSE 0
    END AS semibroad_action_family_id,
    CASE
      WHEN source_action_family_id IN (0, 5, 6, 10, 11, 15, 16) THEN 'unknown_opaque'
      WHEN source_action_family_id IN (1, 14) THEN 'value_transfer'
      WHEN source_action_family_id = 2 THEN 'authorization'
      WHEN source_action_family_id = 3 THEN 'swap_trade'
      WHEN source_action_family_id IN (8, 9) THEN 'nft'
      WHEN source_action_family_id IN (4, 7, 12, 13) THEN 'meta_execution'
      ELSE 'unknown_opaque'
    END AS semibroad_action_family,
    'semibroad_v2' AS version
  FROM source
)
SELECT
  selector,
  name,
  semibroad_action_family_id,
  semibroad_action_family,
  source_action_family_id,
  source_action_family_name,
  version
FROM remapped;
