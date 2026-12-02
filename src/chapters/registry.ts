export interface StageMeta {
  id: number
  title: string
  subtitle: string
}

export interface ChapterMeta {
  id: number
  stageId: number
  slug: string
  title: string
  englishTitle: string
  tagline: string
  shortDesc: string
  accent: string
  accentBg: string
  appTag: string
  levelTitles: [string, string, string]
}

export const STAGES: StageMeta[] = [
  { id: 1, title: '阶段一 · 向量与矩阵基础', subtitle: '建立几何直觉，看懂向量、线性变换与矩阵乘法' },
  { id: 2, title: '阶段二 · 方程组、行列式与子空间', subtitle: '大学线代核心骨架：消元、可逆性、秩与零空间' },
  { id: 3, title: '阶段三 · 正交、近似与视角变换', subtitle: '从投影到最小二乘回归，以及换基看问题' },
  { id: 4, title: '阶段四 · 特征分解、二次型与 SVD', subtitle: '高阶矩阵分解、凸优化正定性与低秩压缩' },
]

export const CHAPTERS: ChapterMeta[] = [
  {
    id: 1,
    stageId: 1,
    slug: 'vectors',
    title: '向量、线性组合与基',
    englishTitle: 'Vectors, Span & Basis',
    tagline: '两个方向，走遍平面',
    shortDesc: '组合两条基础方向抵达任意点，感受共线时为何会少一个维度。',
    accent: '#E85D4A',
    accentBg: '#FEF2F0',
    appTag: '游戏位移 · RGB 混色',
    levelTitles: ['标准方向抵达', '斜交方向组合', '打破共线困局'],
  },
  {
    id: 2,
    stageId: 1,
    slug: 'transform',
    title: '矩阵与线性变换',
    englishTitle: 'Matrices as Linear Transformations',
    tagline: '均匀拉伸一张弹性网格',
    shortDesc: '拖动红绿基向量变形网格与小狐狸，看矩阵两列如何决定整个空间。',
    accent: '#2563EB',
    accentBg: '#EFF6FF',
    appTag: 'CSS / 2D 变换 · 图形渲染',
    levelTitles: ['缩放套框', '旋转与错切', '镜像翻面'],
  },
  {
    id: 3,
    stageId: 1,
    slug: 'multiply',
    title: '矩阵乘法与计算规则',
    englishTitle: 'Matrix Multiplication & Rules',
    tagline: '连续变换 · 行×列点积',
    shortDesc: '分步看懂复合变换为何 AB ≠ BA，并用行×列透视打通手算规则。',
    accent: '#D97706',
    accentBg: '#FFFBEB',
    appTag: '骨骼动画 · GPU 渲染管线',
    levelTitles: ['组合两步变换', '颠倒顺序对比', '单矩阵复刻复合变换'],
  },
  {
    id: 4,
    stageId: 2,
    slug: 'elimination',
    title: '线性方程组与高斯消元',
    englishTitle: 'Linear Systems & Elimination',
    tagline: '行图像交点 · 初等行变换',
    shortDesc: '把斜交直线消元转成横平竖直，一眼看穿唯一解、无解与无穷多解。',
    accent: '#0284C7',
    accentBg: '#F0F9FF',
    appTag: '数值求解 · 电路与结构力学',
    levelTitles: ['行图像求交点', '亲手执行高斯消元', '操控解的三种命运'],
  },
  {
    id: 5,
    stageId: 2,
    slug: 'det-inverse',
    title: '行列式与逆矩阵',
    englishTitle: 'Determinant & Inverse Matrix',
    tagline: '面积变了几倍？还能撤销吗？',
    shortDesc: '看单位方格的面积变化读懂行列式，用逆矩阵把变形精准还原。',
    accent: '#16A34A',
    accentBg: '#F0FDF4',
    appTag: '方程求解 · 奇异检测',
    levelTitles: ['控制面积与翻面', '亲手构造逆矩阵', '几何理解 Ax = b'],
  },
  {
    id: 6,
    stageId: 2,
    slug: 'subspaces',
    title: '秩、列空间与零空间',
    englishTitle: 'Rank, Column & Null Space',
    tagline: '输出能去哪 · 谁被压成零',
    shortDesc: '同时看见列空间与零空间，秒懂秩-零度定理与通解结构 x = xₚ + xₙ。',
    accent: '#059669',
    accentBg: '#ECFDF5',
    appTag: '神经网络维度 · 线性方程通解',
    levelTitles: ['找到零空间方向', '对准一维列空间', '无穷多解：特解 + 零空间'],
  },
  {
    id: 7,
    stageId: 3,
    slug: 'dot-product',
    title: '点积、投影与正交',
    englishTitle: 'Dot Product & Projection',
    tagline: '阳光下的影子 · 方向一致性',
    shortDesc: '通过影子长度看懂点积与正交，并动手体验 AI 词向量语义检索。',
    accent: '#7C3AED',
    accentBg: '#F5F3FF',
    appTag: 'AI Embedding · 余弦相似度',
    levelTitles: ['找到正交方向', '控制投影长度', 'AI 语义检索挑战'],
  },
  {
    id: 8,
    stageId: 3,
    slug: 'ortho-least-squares',
    title: '正交化与最小二乘法',
    englishTitle: 'Gram-Schmidt & Least Squares',
    tagline: '掰直斜交基 · 散点最优拟合',
    shortDesc: '用 Gram-Schmidt 构造标准正交基，并用正交投影解决无解回归问题。',
    accent: '#4F46E5',
    accentBg: '#EEF2FF',
    appTag: 'QR 分解 · 线性回归拟合',
    levelTitles: ['手动完成正交化', '构造标准正交矩阵 Q', '最小二乘拟合直线'],
  },
  {
    id: 9,
    stageId: 3,
    slug: 'change-of-basis',
    title: '基变换与相似矩阵',
    englishTitle: 'Change of Basis & Similarity',
    tagline: '换个坐标系看同一个空间',
    shortDesc: '在双网格间翻译向量坐标，用 P⁻¹AP 理解相似变换的本质。',
    accent: '#EA580C',
    accentBg: '#FFF7ED',
    appTag: '坐标系转换 · 3D 相机视角',
    levelTitles: ['读出新基坐标', '换基让向量变简单', '用相似变换造斜向镜像'],
  },
  {
    id: 10,
    stageId: 4,
    slug: 'eigen',
    title: '特征值、特征向量与对角化',
    englishTitle: 'Eigenvalues & Diagonalization',
    tagline: '方向不变的轴 · 特征基对角化',
    shortDesc: '找出变换后只伸缩不偏转的主轴，看对角化如何让高次幂 Aⁿ 变简单。',
    accent: '#0D9488',
    accentBg: '#F0FDFA',
    appTag: 'PageRank · PCA 降维',
    levelTitles: ['找出两条特征轴', '识别负特征值', '纯旋转的真相'],
  },
  {
    id: 11,
    stageId: 4,
    slug: 'quadratic-forms',
    title: '实对称矩阵与二次型',
    englishTitle: 'Symmetric Matrices & Quadratic Forms',
    tagline: '等高线地形 · 正定与主轴化',
    shortDesc: '用等高线看懂椭圆碗（正定）与马鞍面（不定），旋转主轴消去交叉项。',
    accent: '#BE185D',
    accentBg: '#FDF2F8',
    appTag: '凸优化 · Hessian 矩阵判别',
    levelTitles: ['把马鞍变正定椭圆', '旋转主轴消去交叉项', '构造半正定山谷'],
  },
  {
    id: 12,
    stageId: 4,
    slug: 'svd',
    title: '奇异值分解（SVD）',
    englishTitle: 'Singular Value Decomposition',
    tagline: '旋转→拉伸→旋转 · 分层压缩图片',
    shortDesc: '把任意变换拆成三步，并从大轮廓到细节逐层实时压缩图片。',
    accent: '#DB2777',
    accentBg: '#FDF2F8',
    appTag: '图片压缩 · LoRA 微调',
    levelTitles: ['读出椭圆半轴', '找到压缩甜点区', '极简图与噪点图对比'],
  },
]

export function getChapterMeta(id: number): ChapterMeta | undefined {
  return CHAPTERS.find((c) => c.id === id)
}
