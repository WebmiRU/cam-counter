"""Offline counting on a plain background. Coordinates are original-image pixels."""
from dataclasses import dataclass
import cv2 as cv
import numpy as np


@dataclass
class Region:
    label: int
    area: int
    box: tuple[int, int, int, int]
    center: tuple[int, int]
    peak: float
    shape: np.ndarray
    touches_border: bool
    count: int = 1
    uncertain: bool = False
    reason: str = ""


@dataclass
class Result:
    labels: np.ndarray
    mask: np.ndarray
    regions: list[Region]
    references: list[int]
    threshold: float
    warnings: list[str]

    @property
    def total(self):
        return sum(r.count for r in self.regions)

    @property
    def uncertain(self):
        return sum(r.uncertain for r in self.regions)

    def region_at(self, x, y):
        if 0 <= y < self.labels.shape[0] and 0 <= x < self.labels.shape[1]:
            value = self.labels[y, x]
            return next((r for r in self.regions if r.label == value), None)
        return None


def segment(image, threshold=0):
    """Color distance to the dominant border background in Lab space."""
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 8:
        raise ValueError("Нужно цветное изображение не менее 8×8 пикселей")
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))
    bg = np.median(border, axis=0)
    dist = np.sqrt(np.sum((lab - bg) ** 2, axis=2))
    gray = np.clip(dist, 0, 255).astype(np.uint8)
    if not threshold:
        otsu, _ = cv.threshold(gray, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
        noise = np.percentile(np.linalg.norm(border - bg, axis=1), 80)
        threshold = max(10., min(55., otsu * .65), float(noise) + 3.)
    mask = (dist > threshold).astype(np.uint8) * 255
    return mask, float(threshold)


def extract(mask, min_area):
    n, labels, stats, centers = cv.connectedComponentsWithStats(mask, 8)
    regions = []
    h, w = mask.shape
    for i in range(1, n):
        x,y,bw,bh,area = map(int, stats[i])
        if area < min_area:
            labels[y:y+bh, x:x+bw][labels[y:y+bh, x:x+bw] == i] = 0
            continue
        roi = (labels[y:y+bh, x:x+bw] == i).astype(np.uint8)
        padded = np.pad(roi, 1)
        peak = float(cv.distanceTransform(padded, cv.DIST_L2, 5).max())
        contours, _ = cv.findContours(roi, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        shape = max(contours, key=cv.contourArea)
        regions.append(Region(i, area, (x,y,bw,bh), tuple(map(int, centers[i])), peak, shape,
                              x == 0 or y == 0 or x+bw == w or y+bh == h))
    return labels, regions


def choose_reference(regions):
    # The smallest substantial component is a plausible single specimen, but
    # it may be a side view or debris. Always expose it for user verification.
    candidates = [r for r in regions if not r.touches_border]
    if not candidates:
        return None
    return min(candidates, key=lambda r:r.area)


def core_counts(roi, references):
    """Count substantial distance-transform cores at several thresholds.

    A stable count is only corroborating evidence, not proof: bolts and nuts
    can have multiple cores even when they are single objects.
    """
    dt = cv.distanceTransform(np.pad(roi, 1), cv.DIST_L2, 5)
    counts = []
    min_peak = min(r.peak for r in references)
    min_area = min(r.area for r in references)
    for scale in (.48, .62, .76):
        core = (dt >= max(1.5, min_peak * scale)).astype(np.uint8)
        n, _, stats, _ = cv.connectedComponentsWithStats(core, 8)
        counts.append(sum(int(a) >= max(3, min_area * .025) for a in stats[1:, cv.CC_STAT_AREA]))
    if counts[0] == counts[1] == counts[2]:
        return counts[0]
    return None


def analyze(image, threshold=0, min_area=30, reference_points=()):
    mask, used = segment(image, threshold)
    labels, regions = extract(mask, max(1, int(min_area)))
    res = Result(labels, mask, regions, [], used, [])
    if not regions:
        res.warnings.append("Предметы не найдены. Проверьте фон, порог и минимальную площадь.")
        return res
    if np.count_nonzero(labels) > labels.size * .75:
        res.warnings.append("Маска занимает почти весь кадр: вероятно, фон выделен неверно.")
    refs = []
    for point in reference_points:
        r = res.region_at(*point)
        if r and not r.touches_border and r.label not in [v.label for v in refs]:
            refs.append(r)
    if not refs:
        ref = choose_reference(regions)
        if ref:
            refs = [ref]
            res.warnings.append("Автоэталон: проверьте выделенный синим отдельно лежащий предмет.")
    if not refs:
        res.warnings.append("Нет целого эталона внутри кадра. Подсчёт невозможен.")
        for r in regions:
            r.count, r.uncertain, r.reason = 0, True, "Нет эталона"
        return res
    res.references = [r.label for r in refs]
    if len(refs) == 1:
        res.warnings.append("Одна проекция: предметы на боку и соприкасающиеся группы могут быть неоднозначны. При возможности добавьте другие виды.")
    areas = np.array([r.area for r in refs], dtype=float)
    for r in regions:
        if r.label in res.references:
            continue
        ratio = r.area / areas
        nearest = float(ratio[np.argmin(np.abs(np.log(ratio)))])
        x,y,w,h = r.box
        roi = (labels[y:y+h, x:x+w] == r.label).astype(np.uint8)
        if .65 <= nearest <= 1.48:
            r.count = 1
            # Hu contour moments ignore rotation; aspect ratio is useful for
            # thin side views. Do not reject an unfamiliar shape outright.
            shape_error = min(cv.matchShapes(r.shape, ref.shape, cv.CONTOURS_MATCH_I1, 0) for ref in refs)
            r.uncertain = not (.82 <= nearest <= 1.20) or shape_error > .35
            r.reason = "Площадь близка к одной проекции"
        elif r.area < areas.min() * .65:
            # A thin side view may have a very different area; don't discard it.
            r.count, r.uncertain = 1, True
            r.reason = "Малая проекция или посторонний объект"
        elif r.area <= areas.max() * 1.48:
            r.count, r.uncertain = 1, True
            r.reason = "Промежуточная проекция или группа"
        else:
            guess = max(2, int(round(r.area / float(np.median(areas)))))
            cores = core_counts(roi, refs)
            if cores and cores >= 2 and areas.min() * .55 <= r.area / cores <= areas.max() * 1.65:
                guess = cores
            # A different (unseen) face can be larger than the single reference.
            r.count, r.uncertain = guess, True
            r.reason = "Группа или крупная проекция; оценка по площади и ядрам"
        if r.touches_border:
            r.uncertain = True
            r.reason = "Объект обрезан границей кадра"
    if res.uncertain:
        res.warnings.append("Жёлтые области — предположения, не подтверждённые единицы. Проверьте их или добавьте эталоны разных граней.")
    return res


def render(image, result, show_mask=False):
    out = cv.cvtColor(result.mask, cv.COLOR_GRAY2BGR) if show_mask else image.copy()
    scale = max(.45, min(image.shape[:2]) / 850)
    thickness = max(2, round(scale * 2))
    for i,r in enumerate(result.regions, 1):
        color = (245, 153, 30) if r.label in result.references else ((0, 175, 255) if r.uncertain else (40, 190, 60))
        x,y,w,h = r.box
        cv.rectangle(out, (x,y), (x+w-1,y+h-1), color, thickness)
        label = f"{i}: {r.count}" + ("?" if r.uncertain else "")
        p = (x, max(round(20*scale), y-4))
        cv.putText(out, label, p, cv.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thickness+3, cv.LINE_AA)
        cv.putText(out, label, p, cv.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv.LINE_AA)
    return out
