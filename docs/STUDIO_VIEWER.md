# 分子绘图与三维构象 · Drawing and conformers

## 二维结构编辑

打开结构编辑器，在画布左侧选择键型、环或元素，在画布中点击或拖动。也可以输入 SMILES，按回车或点击「载入」更新画布。输入尚未载入时，画布和提交按钮暂停使用，防止误用旧结构。「还原」恢复打开窗口时的结构。「使用此结构」将结果交回分子工作室。

画布使用 OpenChemLib JS。未编辑时保留输入的 SMILES，绘图后由编辑器重新生成异构 SMILES。请复核电荷、同位素、双键构型和手性，尤其是导入的复杂结构。绘图工具不保证保留任意扩展 SMILES 的全部注解。

## 三维结构复核

本机 RDKit 对一个连通分子加氢，使用 ETKDGv3 最多生成 8 个候选构象。嵌入阶段按重原子 RMSD 0.25 Å 筛去近重复构象，因此实际数量可能较少。含氢原子数上限为 120。默认采用 MMFF94s，参数不全时尝试 UFF。

- 拖动或将焦点移至三维区域后用方向键旋转，滚轮或加减键缩放。可切换球棍、棍状、空间填充三种显示方式。
- 点击两个原子，或用下拉框选择原子编号。切换构象后，窗口会重新计算这对原子的距离，单位为 Å。
- 能量及相对能量按 kcal/mol 显示。ΔE 以本次返回的最小能量为基准。留意「未收敛」警告。该数值只能在同一结构、同一力场的本次构象集合中比较，不能据此判断实验构象占比。未指定立体化学的输入可能只展示一种构型。
- 「导出全部构象 SDF」保留每个构象的三维坐标、显式氢、力场、能量、相对能量和收敛状态。没有 WebGL 时仍可导出。该过程不需要 ZAO 权重，与模型编码时的构象生成相互独立。

## English

Choose a tool on the left, then click or drag on the canvas. Alternatively, type SMILES and use **Load** or Enter before applying. **Reset** restores the starting structure. OpenChemLib JS preserves the original text until the drawing changes, then generates isomeric SMILES. Check charges, isotope labels, stereochemistry and any extensions before using the result.

Local RDKit embeds up to eight conformers of one connected molecule with ETKDGv3 and a 0.25 Å heavy-atom RMSD pruning threshold. The limit is 120 atoms including hydrogen. The force field is MMFF94s when possible, otherwise UFF. Drag or use arrow keys to rotate. Scroll or use + / − to zoom. Select two atoms by clicking them or using the menus to follow their separation across conformers. Compare relative energies only within the same set and check convergence. The minimum returned energy is the reference, and this calculation does not establish equilibrium populations. Unspecified stereochemistry may yield one of several configurations.

**Export all as SDF** includes coordinates, explicit hydrogens and the fields `ForceField`, `Energy_kcal_mol`, `RelativeEnergy_kcal_mol` and `Converged`. SDF export works without WebGL. This preview uses no ZAO weights and runs separately from the encoding workflow.

## Offline assets and provenance

The two JavaScript modules load on demand from the local workbench. No CDN, remote structure service, npm installation or package lifecycle scripts are needed at runtime. The browser sends the SMILES for a 3D request only to the same-origin `POST /api/studio/conformers` endpoint. The pinned, unmodified ESM files are distributed under BSD-3-Clause. See [third-party notices](../app/static/vendor/LICENSES.txt) for the libraries and bundled components.

| Library and source | Published archive and original member | SHA-256 of the shipped file |
| --- | --- | --- |
| [OpenChemLib JS 9.26.0](https://github.com/cheminfo/openchemlib-js/tree/a365da1d195d55cc942d40561be179ddb6301efb) | [npm archive](https://registry.npmjs.org/openchemlib/-/openchemlib-9.26.0.tgz) · `package/dist/openchemlib.js` | `2d7fb693bc4ee83dbc8d3a2fd3cd7edcc0195ac2af3b5daac948b4f99cede4b3` |
| [3Dmol.js 3.0.0](https://github.com/3dmol/3Dmol.js/tree/b351517bb2616ae627ef35a3d4319a3694ee1f3d) | [npm archive](https://registry.npmjs.org/3dmol/-/3dmol-3.0.0.tgz) · `package/build/3Dmol.es6-min.js` | `94e3349c01a2529908714bfc5dd3176a328d941f952df320845adcaaeaa04a82` |

For upgrades, verify each archive against the npm registry's `dist.integrity` SHA-512 value, retain the corresponding license notices, and update the versioned imports, source links and expected digests. Run `python -m unittest tests.test_studio_viewer -v`. The digest check uses only the standard library. The interaction tests require Playwright with Chromium and exercise the real vendored modules against local fixtures.
