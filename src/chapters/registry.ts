export interface ChapterMeta {
  id: number
  slug: string
  title: string
  englishTitle: string
  metaphor: string
  shortDesc: string
  accent: string
  accentBg: string
  appTag: string
  levelTitles: [string, string, string]
}

export const CHAPTERS: ChapterMeta[] = [
  {
    id: 1,
    slug: 'vectors',
    title: '向量与线性组合',
    englishTitle: 'Vectors & Linear Combinations',
    metaphor: '城市导航与地铁线路指令',
    shortDesc: '用两条基础方向指令组合出整个平面，亲手体会“线性相关”为何会把你困在一条直线上。',
    accent: '#E85D4A',
    accentBg: '#FEF2F0',
    appTag: '游戏位移 · 空间坐标',
    levelTitles: ['标准指令寻宝', '斜交地铁组合', '冲破线性相关困局'],
  },
  {
    id: 2,
    slug: 'transform',
    title: '矩阵与线性变换',
    englishTitle: 'Matrices as Linear Transformations',
    metaphor: '弹性橡胶画布与几何小狐狸',
    shortDesc: '直接拖拽红绿基向量揉捏整个空间，看矩阵的每一列如何实时决定小狐狸的拉伸、旋转与翻转。',
    accent: '#2563EB',
    accentBg: '#EFF6FF',
    appTag: '图形渲染 · CSS/2D 变换',
    levelTitles: ['放大镜缩放套框', '旋转与错切变形', '镜像翻转大挑战'],
  },
  {
    id: 3,
    slug: 'multiply',
    title: '矩阵乘法',
    englishTitle: 'Matrix Multiplication',
    metaphor: '动作积木流水线（穿袜穿鞋顺序）',
    shortDesc: '矩阵乘法就是把两个变换动作串成流水线。分步播放动画，一眼看懂为何 AB ≠ BA。',
    accent: '#D97706',
    accentBg: '#FFFBEB',
    appTag: '骨骼动画 · 连续滤镜',
    levelTitles: ['积木流水线拼装', '颠倒顺序的秘密', '单矩阵复刻复合动作'],
  },
  {
    id: 4,
    slug: 'det-inverse',
    title: '行列式与逆矩阵',
    englishTitle: 'Determinant & Inverse Matrix',
    metaphor: '橡皮泥面积倍率器 + 时光倒流机',
    shortDesc: '用单位正方形橡皮泥的面积变化看懂行列式与负面积，再用“时光倒流机”解开 Ax = b 的本质。',
    accent: '#16A34A',
    accentBg: '#F0FDF4',
    appTag: '方程求解 · 降维检测',
    levelTitles: ['掌控橡皮泥面积倍率', '启动时光倒流还原', '逆推 Ax=b 与降维打击'],
  },
  {
    id: 5,
    slug: 'dot-product',
    title: '点积与投影',
    englishTitle: 'Dot Product & Projection',
    metaphor: '阳光下的影子 + AI 词向量雷达',
    shortDesc: '看懂点积如何衡量两个方向的默契度与投影影子，再亲手操作迷你 AI 词向量语义搜索雷达。',
    accent: '#7C3AED',
    accentBg: '#F5F3FF',
    appTag: 'AI Embedding · 余弦相似度',
    levelTitles: ['找到零干扰正交方向', '精准控制阳光影子', 'AI 词向量语义雷达'],
  },
  {
    id: 6,
    slug: 'eigen',
    title: '特征值与特征向量',
    englishTitle: 'Eigenvalues & Eigenvectors',
    metaphor: '空间变形中的定海神针',
    shortDesc: '转动 360° 探测雷达，寻找空间揉捏中“只伸缩、不偏转”的神奇主轴，并观察连续幂次的收敛。',
    accent: '#0D9488',
    accentBg: '#F0FDFA',
    appTag: 'PageRank · 动态系统',
    levelTitles: ['雷达锁定定海神针', '驯服反向负特征值', '纯旋转的神秘真相'],
  },
  {
    id: 7,
    slug: 'svd',
    title: '奇异值分解（SVD）',
    englishTitle: 'Singular Value Decomposition',
    metaphor: '三步变形拆解机 + 图片清晰度调音台',
    shortDesc: '把任意变换拆成“旋转→拉伸→再旋转”三步，再用浏览器本地实时 SVD 压缩图片体验低秩魅力。',
    accent: '#DB2777',
    accentBg: '#FDF2F8',
    appTag: '图片压缩 · 降维去噪',
    levelTitles: ['读懂椭圆奇异值半轴', '图片压缩黄金甜点区', '极简图与噪点图洞察'],
  },
]

export function getChapterMeta(id: number): ChapterMeta | undefined {
  return CHAPTERS.find((c) => c.id === id)
}
