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
    roi: tuple[int, int, int, int] | None = None
    estimated_without_reference: bool = False

    @property
    def has_estimate(self):
        return bool(self.references) or self.estimated_without_reference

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


def central_roi(shape, percent=70):
    """Centered working rectangle, in original-image coordinates."""
    h, w = shape[:2]
    fraction = min(100, max(10, int(percent))) / 100
    rw, rh = max(8, round(w * fraction)), max(8, round(h * fraction))
    rw, rh = min(w, rw), min(h, rh)
    return (w-rw)//2, (h-rh)//2, rw, rh


def background_surface(lab):
    """Robust quadratic background model; ignore the strongest outliers in a coarse grid."""
    h,w = lab.shape[:2]
    gw,gh = min(w,48),min(h,36)
    small = cv.resize(lab, (gw,gh), interpolation=cv.INTER_AREA)
    yy,xx = np.mgrid[-1:1:complex(gh), -1:1:complex(gw)]
    basis = np.stack((np.ones_like(xx),xx,yy,xx*yy,xx*xx,yy*yy),axis=-1).reshape(-1,6)
    values = small.reshape(-1,3)
    # Start with a flat robust background, then iteratively fit the best 75%
    # of samples. Foreground blobs and shadows should not define the surface.
    residual = np.linalg.norm(values - np.median(values,axis=0),axis=1)
    keep = residual <= np.quantile(residual,.75)
    for _ in range(5):
        coeff = np.linalg.lstsq(basis[keep],values[keep],rcond=None)[0]
        residual = np.linalg.norm(basis@coeff-values,axis=1)
        keep = residual <= np.quantile(residual,.75)
    surface = (basis@coeff).reshape(gh,gw,3).astype(np.float32)
    return cv.resize(surface,(w,h),interpolation=cv.INTER_LINEAR)


def segment(image, threshold=0):
    """Color distance from a spatially varying background within the work area."""
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 8:
        raise ValueError("Нужно цветное изображение не менее 8×8 пикселей")
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32)
    bg = background_surface(lab)
    dist = np.linalg.norm(lab-bg,axis=2)
    if not threshold:
        gray = np.clip(dist,0,255).astype(np.uint8)
        otsu,_ = cv.threshold(gray,0,255,cv.THRESH_BINARY | cv.THRESH_OTSU)
        # Estimate noise only from the most background-like majority.
        # Never let a foreign object at the image edge inflate the threshold.
        noise = float(np.percentile(dist,65))
        threshold = max(12., min(55., max(otsu*.60,noise*2.7+4.)))
    mask = (dist > threshold).astype(np.uint8)*255
    return mask,float(threshold)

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


def choose_reference(regions, roi):
    candidates = [r for r in regions if not r.touches_border]
    if not candidates:
        return None
    largest = max(r.area for r in candidates)
    # Reject tiny specks relative to a visible object, but retain a single
    # specimen beside a cluster of up to about a hundred touching objects.
    candidates = [r for r in candidates if r.area >= largest*.008]
    x,y,w,h = roi
    def distance_from_center(r):
        return np.hypot((r.center[0]-x-w/2)/(w/2), (r.center[1]-y-h/2)/(h/2))

    central = [r for r in candidates if distance_from_center(r) <= .65]
    if central:
        central_area = max(r.area for r in central)
        # A tiny peripheral speck should not become the unit scale when much
        # larger substantial foreground is near the center.
        candidates = [r for r in candidates if distance_from_center(r)<=.65 or r.area>=central_area*.08]
    smallest = min(r.area for r in candidates)
    areas = np.array([r.area for r in candidates],dtype=float)

    def score(r):
        distance = distance_from_center(r)
        peers = np.count_nonzero((areas >= .75*r.area) & (areas <= 1.33*r.area))-1
        return 1.3*distance + 1.45*np.log(r.area/smallest) - min(.65,.35*np.log1p(peers))

    return min(candidates,key=score)


def single_region_core_estimate(roi):
    """Conservative provisional count if multiple thresholds agree on core count."""
    dt = cv.distanceTransform(np.pad(roi,1),cv.DIST_L2,5)
    peak = float(dt.max())
    if peak < 3:
        return None
    votes = []
    for fraction in (.35,.48,.60,.70):
        core = (dt >= peak*fraction).astype(np.uint8)
        _,_,stats,_ = cv.connectedComponentsWithStats(core,8)
        areas = sorted((int(a) for a in stats[1:,cv.CC_STAT_AREA]),reverse=True)
        if areas:
            votes.append(sum(a>=max(6,areas[0]*.15) for a in areas))
    if not votes:
        return None
    count = max(set(votes),key=lambda v:(votes.count(v),-v))
    return count if count>=2 and votes.count(count)>=3 else None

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


def analyze(image, threshold=0, min_area=30, reference_points=(), roi_percent=100):
    x,y,w,h = central_roi(image.shape,roi_percent)
    roi = (x,y,w,h)
    local_mask,used = segment(image[y:y+h,x:x+w],threshold)
    local_labels,regions = extract(local_mask,max(1,int(min_area)))
    mask = np.zeros(image.shape[:2],dtype=np.uint8)
    labels = np.zeros(image.shape[:2],dtype=np.int32)
    mask[y:y+h,x:x+w] = local_mask
    labels[y:y+h,x:x+w] = local_labels
    for r in regions:
        bx,by,bw,bh = r.box
        r.box = (bx+x,by+y,bw,bh)
        r.center = (r.center[0]+x,r.center[1]+y)
    res = Result(labels,mask,regions,[],used,[],roi)
    if not regions:
        res.warnings.append("Предметы не найдены. Проверьте фон, порог и минимальную площадь.")
        return res
    if np.count_nonzero(local_labels) > local_labels.size * .75:
        res.warnings.append("Маска занимает почти весь кадр: вероятно, фон выделен неверно.")
    refs = []
    for point in reference_points:
        r = res.region_at(*point)
        if r and not r.touches_border and r.label not in [v.label for v in refs]:
            refs.append(r)
    if not refs:
        ref = choose_reference(regions,roi)
        if ref:
            refs = [ref]
            res.warnings.append("Автоэталон: проверьте выделенный синим отдельно лежащий предмет.")
    if not refs:
        res.warnings.append("Нет целого эталона внутри кадра. Подсчёт невозможен.")
        for r in regions:
            r.count, r.uncertain, r.reason = 0, True, "Нет эталона"
        return res
    res.references = [r.label for r in refs]
    # Remove tiny specks rather than treating a dust particle as another item.
    # Manual references remain intact even if their projected area is small.
    floor = min(r.area for r in refs)*.045
    for r in regions:
        if r.label not in res.references and r.area < floor:
            bx,by,bw,bh = r.box
            block = labels[by:by+bh,bx:bx+bw]
            block[block == r.label] = 0
    regions[:] = [r for r in regions if r.label in res.references or r.area >= floor]
    mask[:] = (labels != 0).astype(np.uint8)*255
    if len(regions) == 1 and not reference_points:
        r = regions[0]
        bx,by,bw,bh = r.box
        blob = (labels[by:by+bh,bx:bx+bw] == r.label).astype(np.uint8)
        guess = single_region_core_estimate(blob)
        if guess is not None:
            r.count, r.uncertain = guess, True
            r.reason = "Приблизительно по центрам слитной области, без отдельного эталона"
            res.references = []
            res.estimated_without_reference = True
            res.warnings = ["Отдельный эталон не найден: предметы или тени слились. Показана предварительная оценка по устойчивым центрам; проверьте её или уберите тени."]
            return res
    if len(refs) == 1:
        res.warnings.append("Одна проекция: предметы на боку и соприкасающиеся группы могут быть неоднозначны. При возможности добавьте другие виды.")
    areas = np.array([r.area for r in refs], dtype=float)
    for r in regions:
        if r.label in res.references:
            continue
        if r.touches_border:
            r.count, r.uncertain, r.reason = 0, True, "Область обрезана рабочей рамкой; не включена в итог"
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
    if result.roi is not None:
        draw_work_area(out,result.roi)
    return out

def draw_work_area(image,roi):
    x,y,w,h = roi
    if (x,y,w,h) != (0,0,image.shape[1],image.shape[0]):
        thickness = max(1,round(min(image.shape[:2])/500))
        cv.rectangle(image,(x,y),(x+w-1,y+h-1),(255,210,70),thickness)
    return image
