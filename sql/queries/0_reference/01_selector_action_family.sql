CREATE OR REPLACE TABLE `project-86010ad2-aca7-4880-9f2.eth_ml.selector_action_family` AS

-- Static selector-to-family mapping used as the base taxonomy for true contract
-- calls. The downstream feature query applies structural overrides to produce
-- the full 17-family pipeline taxonomy:
--   14 native_transfer  when has_calldata=0 and recipient_is_contract=0
--   15 contract_empty_calldata when has_calldata=0 and recipient_is_contract=1
--   16 eoa_data         when has_calldata=1 and recipient_is_contract=0
-- The legacy '0x' row is kept for backward compatibility, but the structural
-- rules take precedence in model_features_v2_jan_2024.
-- Version: v1 + native_transfer/contract_empty_calldata/eoa_data structural override (2024-01 pipeline)
-- Source: agent_selectors_fast.json (171 selector entries) + v2 additions (6 selectors) + explicit legacy '0x' mapping
-- Unmapped selectors default to action_family_id = 0 (unknown) via COALESCE at join time
-- Semibroad candidates:
--   - 0_reference/02_selector_action_family_semibroad_v1.sql (8 classes)
--   - 0_reference/02_selector_action_family_semibroad_v2.sql (6 classes)
-- The latest v2 drops portfolio_ops and bridge_crosschain as standalone targets.
-- without changing this canonical 17-family reference table.
--
-- Taxonomy:
--   0  unknown              fallback / admin / callbacks / residual unmapped calls
--   1  transfer             token movement (transfer, transferFrom)
--   2  approval             token approvals (approve, permit, setApprovalForAll)
--   3  swap                 token trading (Uniswap, CowSwap, 1inch, OKX, MetaMask)
--   4  bridge               cross-chain (LiFi, Across, Hop, CBridge)
--   5  lending              lending protocols (Aave supply/borrow/repay)
--   6  wrap                 ETH wrapping (WETH deposit/withdraw)
--   7  multicall            batching (Multicall3, router multicall)
--   8  nft_transfer         NFT movement (safeTransferFrom, safeBatchTransferFrom)
--   9  nft_mint             NFT lifecycle (mint, burn)
--  10  liquidity            LP management (Uniswap V3 liquidity ops)
--  11  staking              staking / rewards
--  12  account_abstraction  AA wallets (handleOps, bundler)
--  13  router_generic       universal routers (execute)
--  14  native_transfer          structural empty-calldata transfer to an EOA
--  15  contract_empty_calldata  structural empty-calldata tx to a contract
--  16  eoa_data                 structural non-empty-calldata tx to an EOA

SELECT DISTINCT * FROM UNNEST([
  -- ===== 0: unknown (admin, callbacks, rollup) =====
  STRUCT('0x13af4035' AS selector, 'setOwner'               AS name, 0 AS action_family_id, 'v1' AS version),
  STRUCT('0x150b7a02', 'onERC721Received',       0, 'v1'),
  STRUCT('0x8a7c195f', 'enableFeeAmount',        0, 'v1'),
  STRUCT('0xc7523d79', 'claimSequencerRewards',  0, 'v1'),
  STRUCT('0xd768df6e', 'claimProverRewards',     0, 'v1'),

  -- ===== 14: native_transfer (empty calldata) =====
  STRUCT('0x', 'nativeTransfer', 14, 'v1'),

  -- ===== 1: transfer =====
  STRUCT('0x0d58b1db', 'transferFrom',               1, 'v1'),  -- permit2
  STRUCT('0x23b872dd', 'transferFrom',               1, 'v1'),  -- erc20/nfts/weth
  STRUCT('0x36c78516', 'transferFrom',               1, 'v1'),  -- permit2
  STRUCT('0x88b7ab63', 'receiveWithAuthorization',   1, 'v1'),
  STRUCT('0xa9059cbb', 'transfer',                   1, 'v1'),
  STRUCT('0xcf092995', 'transferWithAuthorization',  1, 'v1'),
  STRUCT('0xe3ee160e', 'transferWithAuthorization',  1, 'v1'),
  STRUCT('0xef55bec6', 'receiveWithAuthorization',   1, 'v1'),

  -- ===== 2: approval =====
  STRUCT('0x095ea7b3', 'approve',                    2, 'v1'),
  STRUCT('0x137c29fe', 'permitWitnessTransferFrom',  2, 'v1'),
  STRUCT('0x2a2d80d1', 'permit',                     2, 'v1'),
  STRUCT('0x30f28b7a', 'permitTransferFrom',         2, 'v1'),
  STRUCT('0x39509351', 'increaseAllowance',          2, 'v1'),
  STRUCT('0x7ac2ff7b', 'permit',                     2, 'v1'),
  STRUCT('0x87517c45', 'approve',                    2, 'v1'),  -- permit2
  STRUCT('0x9fd5a6cf', 'permit',                     2, 'v1'),
  STRUCT('0xa22cb465', 'setApprovalForAll',          2, 'v1'),
  STRUCT('0xa457c2d7', 'decreaseAllowance',          2, 'v1'),
  STRUCT('0xcc53287f', 'lockdown',                   2, 'v1'),  -- permit2
  STRUCT('0xd505accf', 'permit',                     2, 'v1'),
  STRUCT('0xedd9444b', 'permitTransferFrom',         2, 'v1'),
  STRUCT('0xfe8ec1a7', 'permitWitnessTransferFrom',  2, 'v1'),

  -- ===== 3: swap =====
  STRUCT('0x03b87e5f', 'smartSwapTo',                        3, 'v1'),
  STRUCT('0x04e45aaf', 'exactInputSingle',                   3, 'v1'),
  STRUCT('0x08298b5a', 'unxswapTo',                          3, 'v1'),
  STRUCT('0x09b81346', 'exactOutput',                        3, 'v1'),
  STRUCT('0x0c307f76', 'dagSwapTo',                          3, 'v1'),
  STRUCT('0x0d5f0e3b', 'uniswapV3SwapTo',                   3, 'v1'),
  STRUCT('0x2213bc0b', 'exec',                               3, 'v1'),  -- 0x swap router
  STRUCT('0x2c57e884', 'swapTokensMultipleV3ERC20ToNative',  3, 'v1'),  -- lifi pure swap
  STRUCT('0x414bf389', 'exactInputSingle',                   3, 'v1'),
  STRUCT('0x42712a67', 'swapTokensForExactTokens',           3, 'v1'),
  STRUCT('0x4630a0d8', 'swapTokensGeneric',                  3, 'v1'),  -- lifi pure swap
  STRUCT('0x4666fc80', 'swapTokensSingleV3ERC20ToERC20',     3, 'v1'),  -- lifi pure swap
  STRUCT('0x472b43f3', 'swapExactTokensForTokens',           3, 'v1'),
  STRUCT('0x5023b4df', 'exactOutputSingle',                  3, 'v1'),
  STRUCT('0x591b3d08', 'smartSwapByInvestWithRefund',         3, 'v1'),
  STRUCT('0x5f575529', 'swap',                               3, 'v1'),  -- metamask
  STRUCT('0x5fd9ae2e', 'swapTokensMultipleV3ERC20ToERC20',   3, 'v1'),  -- lifi pure swap
  STRUCT('0x6b68764c', 'swapUsingGasToken',                  3, 'v1'),  -- metamask
  STRUCT('0x733214a3', 'swapTokensSingleV3ERC20ToNative',    3, 'v1'),  -- lifi pure swap
  STRUCT('0x736eac0b', 'swapTokensMultipleV3NativeToERC20',  3, 'v1'),  -- lifi pure swap
  STRUCT('0x845a101f', 'swap',                               3, 'v1'),  -- cow swap
  STRUCT('0x9871efa4', 'unxswapByOrderId',                   3, 'v1'),
  STRUCT('0x98d2ac62', 'swapWrapToWithBaseRequest',          3, 'v1'),
  STRUCT('0xaf7060fd', 'swapTokensSingleV3NativeToERC20',    3, 'v1'),  -- lifi pure swap
  STRUCT('0xb858183f', 'exactInput',                         3, 'v1'),
  STRUCT('0xb8815477', 'unxswapToWithBaseRequest',           3, 'v1'),
  STRUCT('0xc04b8d59', 'exactInput',                         3, 'v1'),
  STRUCT('0xdb3e2198', 'exactOutputSingle',                  3, 'v1'),
  STRUCT('0xe99bfa95', 'smartSwapByInvest',                  3, 'v1'),
  STRUCT('0xf28c0498', 'exactOutput',                        3, 'v1'),
  STRUCT('0xf2c42696', 'dagSwapByOrderId',                   3, 'v1'),
  -- v2: fee-on-transfer routers + 1inch fusion + 0x
  STRUCT('0xb6f9de95', 'swapExactETHForTokensSupportingFeeOnTransferTokens',  3, 'v2'),
  STRUCT('0x791ac947', 'swapExactTokensForETHSupportingFeeOnTransferTokens',  3, 'v2'),
  STRUCT('0xd9627aa4', 'sellToUniswap',                     3, 'v2'),  -- 0x protocol
  STRUCT('0x020965d0', 'settle',                            3, 'v2'),  -- 1inch fusion resolver
  STRUCT('0x0162e2d0', 'swapETHForExactTokens',             3, 'v2'),

  -- ===== 4: bridge =====
  STRUCT('0xee3b8dc2', 'initiateWithdraw',       4, 'v1'),  -- aztec rollup → bridge
  STRUCT('0xf85494de', 'finalizeWithdraw',       4, 'v1'),  -- aztec rollup → bridge
  STRUCT('0x46c6dfdf', 'submitEpochRootProof',   4, 'v1'),  -- aztec rollup → bridge
  STRUCT('0x6902c67b', 'deposit',                4, 'v1'),  -- aztec rollup → bridge
  STRUCT('0x07ff8bfe', 'swapAndBridgeWithAuthorization',              4, 'v1'),
  STRUCT('0x110560ad', 'swapAndBridge',                               4, 'v1'),
  STRUCT('0x1458d7ad', 'executeCallAndWithdraw',                      4, 'v1'),  -- lifi
  STRUCT('0x1542ce53', 'depositWithPermit',                           4, 'v1'),
  STRUCT('0x1794958f', 'swapAndStartBridgeTokensViaAcrossV4',        4, 'v1'),
  STRUCT('0x1dc3017e', 'startBridgeTokensViaAcrossV3NativeMin',      4, 'v1'),
  STRUCT('0x21a3af52', 'swapAndStartBridgeTokensViaUnit',            4, 'v1'),
  STRUCT('0x22256e89', 'swapAndStartBridgeTokensViaMegaETHBridge',   4, 'v1'),
  STRUCT('0x25d374e8', 'swapAndStartBridgeTokensViaRelay',           4, 'v1'),
  STRUCT('0x28832cbd', 'swapAndStartBridgeTokensViaAcrossV3',        4, 'v1'),
  STRUCT('0x2c7d2db0', 'swapAndStartBridgeTokensViaDeBridgeDln',     4, 'v1'),
  STRUCT('0x2e378115', 'fillV3Relay',                                 4, 'v1'),
  STRUCT('0x30c48952', 'swapAndStartBridgeTokensViaMayan',           4, 'v1'),
  STRUCT('0x3cc9517b', 'swapAndStartBridgeTokensViaArbitrumBridge',  4, 'v1'),
  STRUCT('0x4019dcea', 'swapAndStartBridgeTokensViaPolymerCCTP',     4, 'v1'),
  STRUCT('0x42afe79a', 'swapAndStartBridgeTokensViaHopL1ERC20',      4, 'v1'),
  STRUCT('0x482c6a85', 'swapAndStartBridgeTokensViaCBridge',         4, 'v1'),
  STRUCT('0x4f3b0759', 'swapAndStartBridgeTokensViaCelerCircleBridge', 4, 'v1'),
  STRUCT('0x541f4f14', 'depositFor',                                  4, 'v1'),
  STRUCT('0x5627b1f3', 'swapAndStartBridgeTokensViaLiFiIntentEscrow', 4, 'v1'),
  STRUCT('0x56da359a', 'swapAndBridgeWithPermit2',                    4, 'v1'),
  STRUCT('0x577f51f8', 'speedUpV3Deposit',                            4, 'v1'),
  STRUCT('0x5bb5d448', 'swapAndStartBridgeTokensViaOptimismBridge',   4, 'v1'),
  STRUCT('0x606326ff', 'swapAndStartBridgeTokensViaGasZip',          4, 'v1'),
  STRUCT('0x63267469', 'swapAndStartBridgeTokensViaAllBridge',       4, 'v1'),
  STRUCT('0x656a20e6', 'depositNative',                               4, 'v1'),
  STRUCT('0x6e067161', 'swapAndStartBridgeTokensViaSymbiosis',       4, 'v1'),
  STRUCT('0x711bc67b', 'depositWithAuthorization',                    4, 'v1'),
  STRUCT('0x76ad76fe', 'swapAndStartBridgeTokensViaGarden',          4, 'v1'),
  STRUCT('0x7aef642c', 'depositV3Now',                                4, 'v1'),
  STRUCT('0x7b939232', 'depositV3',                                   4, 'v1'),
  STRUCT('0x7bf96e0a', 'swapAndStartBridgeTokensViaGnosisBridge',    4, 'v1'),
  STRUCT('0x805e1148', 'swapAndBridgeWithPermit',                     4, 'v1'),
  STRUCT('0x82e2c43f', 'fill',                                        4, 'v1'),
  STRUCT('0x8b15788e', 'unsafeDeposit',                               4, 'v1'),
  STRUCT('0x8d03f456', 'swapAndStartBridgeTokensViaHopL1Native',     4, 'v1'),
  STRUCT('0x8fab0663', 'swapAndStartBridgeTokensViaCelerCircleBridge', 4, 'v1'),
  STRUCT('0x95726782', 'swapAndStartBridgeTokensViaOmniBridge',      4, 'v1'),
  STRUCT('0x97943aa9', 'fillRelayWithUpdatedDeposit',                 4, 'v1'),
  STRUCT('0x9c4b6dd9', 'swapAndStartBridgeTokensViaGlacis',          4, 'v1'),
  STRUCT('0x9e75aa95', 'swapAndStartBridgeTokensViaEco',             4, 'v1'),
  STRUCT('0xa01fe784', 'swapAndStartBridgeTokensViaHop',             4, 'v1'),
  STRUCT('0xa3443faa', 'swapAndStartBridgeTokensViaRelayDepository', 4, 'v1'),
  STRUCT('0xa6010a66', 'swapAndStartBridgeTokensViaStargate',        4, 'v1'),
  STRUCT('0xa8f66666', 'swapAndStartBridgeTokensViaSquid',           4, 'v1'),
  STRUCT('0xad5425c6', 'deposit',                                     4, 'v1'),  -- across
  STRUCT('0xad673d88', 'swapAndStartBridgeTokensViaThorSwap',        4, 'v1'),
  STRUCT('0xb4f37581', 'swapAndStartBridgeTokensViaPolygonBridge',   4, 'v1'),
  STRUCT('0xbabb6aac', 'speedUpDeposit',                              4, 'v1'),
  STRUCT('0xc92192a6', 'deposit',                                     4, 'v1'),  -- across verifier
  STRUCT('0xca360ae0', 'swapAndStartBridgeTokensViaHopL2Native',     4, 'v1'),
  STRUCT('0xcd48728d', 'startBridgeTokensViaAcrossV3ERC20Packed',    4, 'v1'),
  STRUCT('0xd24c2325', 'startBridgeTokensViaAcrossV3ERC20Min',       4, 'v1'),
  STRUCT('0xd2aca1a4', 'depositWithPermit2',                          4, 'v1'),
  STRUCT('0xd40e64cc', 'swapAndStartBridgeTokensViaHopL2ERC20',      4, 'v1'),
  STRUCT('0xd9caed12', 'withdraw',                                    4, 'v1'),  -- lifi
  STRUCT('0xdeff4b24', 'fillRelay',                                   4, 'v1'),
  STRUCT('0xdf834e15', 'startBridgeTokensViaAcrossV3NativePacked',   4, 'v1'),
  STRUCT('0xe10c04c1', 'swapAndStartBridgeTokensViaGlacis',          4, 'v1'),
  STRUCT('0xea86bd46', 'depositNow',                                  4, 'v1'),
  STRUCT('0xee3314a1', 'swapAndStartBridgeTokensViaChainflip',       4, 'v1'),

  -- ===== 5: lending =====
  STRUCT('0x02c205f0', 'supplyWithPermit',   5, 'v1'),
  STRUCT('0x2dad97d4', 'repayWithATokens',   5, 'v1'),
  STRUCT('0x573ade81', 'repay',              5, 'v1'),
  STRUCT('0x617ba037', 'supply',             5, 'v1'),
  STRUCT('0x69328dec', 'withdraw',           5, 'v1'),  -- aave
  STRUCT('0xa415bcad', 'borrow',             5, 'v1'),
  STRUCT('0xe8eda9df', 'deposit',            5, 'v1'),  -- aave
  STRUCT('0xee3e210b', 'repayWithPermit',    5, 'v1'),

  -- ===== 6: wrap =====
  STRUCT('0x1c58db4f', 'wrapETH',    6, 'v1'),
  STRUCT('0x2e1a7d4d', 'withdraw',   6, 'v1'),  -- weth
  STRUCT('0xd0e30db0', 'deposit',    6, 'v1'),  -- weth

  -- ===== 7: multicall =====
  STRUCT('0x1749e1e3', 'multicall',             7, 'v1'),
  STRUCT('0x174dea71', 'aggregate3Value',       7, 'v1'),
  STRUCT('0x1f0464d1', 'multicall',             7, 'v1'),
  STRUCT('0x252dba42', 'aggregate',             7, 'v1'),
  STRUCT('0x399542e9', 'tryBlockAndAggregate',  7, 'v1'),
  STRUCT('0x437b9116', 'tryMulticall',          7, 'v1'),
  STRUCT('0x5ae401dc', 'multicall',             7, 'v1'),
  STRUCT('0x82ad56cb', 'aggregate3',            7, 'v1'),
  STRUCT('0xac9650d8', 'multicall',             7, 'v1'),
  STRUCT('0xbce38bd7', 'tryAggregate',          7, 'v1'),
  STRUCT('0xc3077fa9', 'blockAndAggregate',     7, 'v1'),

  -- ===== 8: nft_transfer =====
  STRUCT('0x2eb2c2d6', 'safeBatchTransferFrom', 8, 'v1'),
  STRUCT('0x42842e0e', 'safeTransferFrom',      8, 'v1'),
  STRUCT('0xb88d4fde', 'safeTransferFrom',      8, 'v1'),
  STRUCT('0xf242432a', 'safeTransferFrom',      8, 'v1'),

  -- ===== 9: nft_mint =====
  STRUCT('0x1f7fdffa', 'mintBatch',   9, 'v1'),
  STRUCT('0x40c10f19', 'mint',        9, 'v1'),
  STRUCT('0x42966c68', 'burn',        9, 'v1'),
  STRUCT('0x6a627842', 'safeMint',    9, 'v1'),
  STRUCT('0x6b20c454', 'burnBatch',   9, 'v1'),
  STRUCT('0x731133e9', 'mint',        9, 'v1'),
  STRUCT('0xf5298aca', 'burn',        9, 'v1'),

  -- ===== 10: liquidity =====
  STRUCT('0x0c49ccbe', 'decreaseLiquidity', 10, 'v1'),
  STRUCT('0x219f5d17', 'increaseLiquidity', 10, 'v1'),
  STRUCT('0x88316456', 'mint',              10, 'v1'),  -- LP position mint
  STRUCT('0xa1671295', 'createPool',        10, 'v1'),
  STRUCT('0xfc6f7865', 'collect',           10, 'v1'),

  -- ===== 11: staking =====
  STRUCT('0x26bfee04', 'transferDeposit',   11, 'v1'),
  STRUCT('0x2f2d783d', 'claimReward',       11, 'v1'),
  STRUCT('0x3c423f0b', 'withdrawToken',     11, 'v1'),
  STRUCT('0x5cc5e3d9', 'createIncentive',   11, 'v1'),
  STRUCT('0xb5ada6e4', 'endIncentive',      11, 'v1'),
  STRUCT('0xf2d2909b', 'stakeToken',        11, 'v1'),
  STRUCT('0xf549ab42', 'unstakeToken',      11, 'v1'),
  STRUCT('0x304c2c03', 'claim',             11, 'v2'),  -- airdrop / rewards claim

  -- ===== 12: account_abstraction =====
  STRUCT('0x765e827f', 'handleOps', 12, 'v1'),

  -- ===== 13: router_generic =====
  STRUCT('0x24856bc3', 'execute', 13, 'v1'),
  STRUCT('0x3593564c', 'execute', 13, 'v1')
]);
