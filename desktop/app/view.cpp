// SPDX-License-Identifier: GPL-3.0-or-later
#include "view.hpp"
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QWheelEvent>
#include <algorithm>
#include <numeric>
#include <map>
#include <array>
#include <openmx/desktop/document.hpp>

using namespace openmx::desktop;
namespace {
QColor atomColor(const std::string &e) {
  if (e == "H")
    return QColor("#e5eaf0");
  if (e == "C")
    return QColor("#718098");
  if (e == "O")
    return QColor("#ef6674");
  if (e == "N")
    return QColor("#6897f5");
  if (e == "S")
    return QColor("#f0cf65");
  if (e == "Si")
    return QColor("#d9a68b");
  if (e == "Fe")
    return QColor("#da966d");
  if (e == "Cl" || e == "F")
    return QColor("#79c78a");
  if (e == "Ga")
    return QColor("#b1a5db");
  if (e == "As")
    return QColor("#bd8ba5");
  return QColor("#80c2bd");
}
} // namespace
StructureView::StructureView(QWidget *parent) : QWidget(parent) {
  setMinimumSize(380, 320);
  setMouseTracking(true);
  setFocusPolicy(Qt::StrongFocus);
  rotation_ = QQuaternion::fromEulerAngles(-22, -30, 0);
}
Vec3 StructureView::rotated(Vec3 p) const {
  const auto v =
      rotation_.rotatedVector(QVector3D(float(p.x), float(p.y), float(p.z)));
  return {v.x(), v.y(), v.z()};
}
StructureView::Projection StructureView::project(Vec3 p) const {
  const auto v = rotated(p - center_);
  const double s = scale_ * zoom_;
  return {
      {width() / 2.0 + pan_.x() + v.x * s, height() / 2.0 + pan_.y() - v.y * s},
      v.z};
}
void StructureView::setStructure(Structure s, bool editable) {
  structure_ = std::move(s);
  editable_ = editable;
  bonds_.clear();
  if (structure_.atoms.size() <= 3000) {
    const auto &atoms = structure_.atoms;
    std::vector<double> radii;
    radii.reserve(atoms.size());
    double cellWidth = 1;
    for (const auto &atom : atoms) {
      radii.push_back(covalent_radius(atom.element));
      cellWidth = std::max(cellWidth, 2.4 * radii.back());
    }
    using Bin = std::array<double, 3>;
    std::map<Bin, std::vector<std::size_t>> bins;
    for (std::size_t i = 0; i < atoms.size(); ++i) {
      const auto &p = atoms[i].position;
      const Bin bin{std::floor(p.x/cellWidth), std::floor(p.y/cellWidth), std::floor(p.z/cellWidth)};
      for (int x = -1; x <= 1; ++x) for (int y = -1; y <= 1; ++y) for (int z = -1; z <= 1; ++z) {
        const auto near = bins.find({bin[0]+x, bin[1]+y, bin[2]+z});
        if (near == bins.end()) continue;
        for (const auto j : near->second) {
          const double distance = norm(p - atoms[j].position);
          if (distance > .15 && distance < 1.2*(radii[i]+radii[j])) bonds_.emplace_back(i,j);
        }
      }
      bins[bin].push_back(i);
    }
  }
  if (selected_ >= int(structure_.atoms.size()))
    selected_ = -1;
  update();
}
void StructureView::setSurface(std::vector<Triangle> triangles) {
  mesh_ = std::move(triangles);
  resetView();
}
void StructureView::clearSurface() {
  mesh_.clear();
  update();
}
void StructureView::setSelected(int atom) {
  selected_ = atom;
  update();
}
void StructureView::resetView() {
  Vec3 lo{1e100, 1e100, 1e100}, hi{-1e100, -1e100, -1e100};
  bool have = false;
  const auto add = [&](Vec3 p) {
    for (std::size_t j = 0; j < 3; ++j) {
      lo[j] = std::min(lo[j], p[j]);
      hi[j] = std::max(hi[j], p[j]);
    }
    have = true;
  };
  for (const auto &a : structure_.atoms)
    add(a.position);
  for (const auto &t : mesh_)
    for (const auto &p : t.p)
      add(p);
  if (structure_.periodic)
    for (int i = 0; i < 8; ++i)
      add(structure_.cell.cartesian(
          {double(i & 1), double((i >> 1) & 1), double((i >> 2) & 1)}));
  center_ = have ? (lo + hi) / 2 : Vec3{};
  scale_ = std::max(1.0, std::min(width(), height()) * .75 /
                             std::max(2.0, norm(hi - lo)));
  zoom_ = 1;
  pan_ = {};
  update();
}
void StructureView::paintEvent(QPaintEvent *) {
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  p.fillRect(rect(), QColor("#101b2d"));
  if (structure_.atoms.empty() && mesh_.empty()) {
    p.setPen(QColor("#9aaac0"));
    p.drawText(
        rect(), Qt::AlignCenter,
        QString::fromUtf8("OpenMX入力ファイル・CIF・XYZを開いてください"));
    return;
  }
  struct Item {
    double depth;
    int type;
    std::size_t index;
  };
  std::vector<Item> items;
  items.reserve(mesh_.size() + structure_.atoms.size());
  for (std::size_t i = 0; i < mesh_.size(); ++i) {
    double d = 0;
    for (const auto &v : mesh_[i].p)
      d += project(v).depth;
    items.push_back({d / 3, 0, i});
  }
  for (std::size_t i = 0; i < structure_.atoms.size(); ++i)
    items.push_back({project(structure_.atoms[i].position).depth, 1, i});
  std::sort(items.begin(), items.end(),
            [](const Item &a, const Item &b) { return a.depth < b.depth; });
  if (structure_.periodic) {
    p.setPen(QPen(QColor("#7187a7"), 1, Qt::DashLine));
    for (int i = 0; i < 8; ++i)
      for (int bit = 0; bit < 3; ++bit)
        if (!(i & (1 << bit))) {
          const int j = i | (1 << bit);
          p.drawLine(project(structure_.cell.cartesian({double(i & 1),
                                                        double((i >> 1) & 1),
                                                        double((i >> 2) & 1)}))
                         .p,
                     project(structure_.cell.cartesian({double(j & 1),
                                                        double((j >> 1) & 1),
                                                        double((j >> 2) & 1)}))
                         .p);
        }
  }
  // Bonds are a visualization heuristic; the atomic coordinates stay exact.
  if (structure_.atoms.size() <= 3000) {
    p.setPen(QPen(QColor("#536883"),
                  std::clamp(scale_ * zoom_ * .045, 1.0, 4.0), Qt::SolidLine,
                  Qt::RoundCap));
    for (const auto &[i, j] : bonds_)
      p.drawLine(project(structure_.atoms[i].position).p, project(structure_.atoms[j].position).p);
  }
  for (const auto &item : items) {
    if (item.type == 0) {
      const auto &t = mesh_[item.index];
      const auto n = rotated(cross(t.p[1] - t.p[0], t.p[2] - t.p[0]));
      const double light = .42 + .58 * std::abs(n.z) / std::max(1e-20, norm(n));
      const double w =
          std::clamp((t.weight[0] + t.weight[1] + t.weight[2]) / 3, 0.0, 1.0);
      QColor c =
          t.channel < 0 ? QColor("#5d9be9")
          : t.channel > 0
              ? QColor("#ef7481")
              : QColor::fromRgbF(.20 + .68 * w, .65 - .34 * w, .82 - .42 * w);
      c.setRedF(std::clamp(c.redF() * light, 0.0, 1.0));
      c.setGreenF(std::clamp(c.greenF() * light, 0.0, 1.0));
      c.setBlueF(std::clamp(c.blueF() * light, 0.0, 1.0));
      QPolygonF polygon;
      for (const auto &a : t.p)
        polygon << project(a).p;
      p.setPen(Qt::NoPen);
      p.setBrush(c);
      p.drawPolygon(polygon);
    } else {
      const auto &a = structure_.atoms[item.index];
      const auto q = project(a.position).p;
      const double r = std::clamp(
          covalent_radius(a.element) * .34 * scale_ * zoom_, 3.5, 60.0);
      const auto c = atomColor(a.element);
      QRadialGradient gradient(q - QPointF(r * .32, r * .38), r * 1.35);
      gradient.setColorAt(0, c.lighter(155));
      gradient.setColorAt(.5, c);
      gradient.setColorAt(1, c.darker(190));
      p.setBrush(gradient);
      p.setPen(
          QPen(int(item.index) == selected_ ? QColor("#f1d178") : c.darker(145),
               int(item.index) == selected_ ? 3 : 1));
      p.drawEllipse(q, r, r);
      if (r > 10) {
        p.setPen(a.element == "H" ? QColor("#26364d") : Qt::white);
        p.drawText(QRectF(q.x() - r, q.y() - r, r * 2, r * 2), Qt::AlignCenter,
                   QString::fromStdString(a.element));
      }
    }
  }
  p.setPen(QColor("#9caec6"));
  p.drawText(QRect(14, 12, width() - 28, 42), Qt::AlignLeft | Qt::AlignTop,
             QString::fromUtf8(
                 "ドラッグ: 回転   ホイール: 拡大縮小   右ドラッグ: "
                 "移動\nShift＋ドラッグ: 原子移動   ダブルクリック: 全体表示"));
  const Vec3 origin = center_;
  const auto q = QPointF(42, height() - 42);
  for (std::size_t j = 0; j < 3; ++j) {
    Vec3 e;
    e[j] = 1;
    auto r = rotated(e);
    const QColor c = j == 0   ? QColor("#ed7782")
                     : j == 1 ? QColor("#82cf9b")
                              : QColor("#82a7ed");
    p.setPen(QPen(c, 2));
    p.drawLine(q, q + QPointF(r.x * 26, -r.y * 26));
    p.drawText(q + QPointF(r.x * 31, -r.y * 31), j == 0   ? "x"
                                                 : j == 1 ? "y"
                                                          : "z");
  }
  (void)origin;
}
int StructureView::pick(QPointF point) const {
  int result = -1;
  double depth = -1e100;
  for (std::size_t i = 0; i < structure_.atoms.size(); ++i) {
    const auto q = project(structure_.atoms[i].position);
    const double r =
        std::max(7.0, covalent_radius(structure_.atoms[i].element) * .34 *
                          scale_ * zoom_);
    const auto d = q.p - point;
    if (dot(Vec3{d.x(), d.y(), 0}, Vec3{d.x(), d.y(), 0}) <= r * r &&
        q.depth > depth) {
      result = int(i);
      depth = q.depth;
    }
  }
  return result;
}
void StructureView::mousePressEvent(QMouseEvent *e) {
  last_ = e->position();
  dragging_ = true;
  selected_ = pick(last_);
  drag_atom_ = editable_ && selected_ >= 0 &&
               e->modifiers().testFlag(Qt::ShiftModifier) &&
               e->button() == Qt::LeftButton;
  if (selected_ >= 0 && selected)
    selected(selected_);
  update();
}
void StructureView::mouseMoveEvent(QMouseEvent *e) {
  if (!dragging_)
    return;
  const auto delta = e->position() - last_;
  last_ = e->position();
  if (drag_atom_) {
    const auto local = rotation_.conjugated().rotatedVector(
        QVector3D(float(delta.x() / (scale_ * zoom_)),
                  float(-delta.y() / (scale_ * zoom_)), 0));
    auto &a = structure_.atoms[std::size_t(selected_)];
    a.position = a.position + Vec3{local.x(), local.y(), local.z()};
    if (moved)
      moved(selected_, a.position);
  } else if (e->buttons().testFlag(Qt::RightButton) ||
             e->buttons().testFlag(Qt::MiddleButton))
    pan_ += delta;
  else if (e->buttons().testFlag(Qt::LeftButton))
    rotation_ = QQuaternion::fromEulerAngles(float(delta.y() * .5),
                                             float(delta.x() * .5), 0) *
                rotation_;
  update();
}
void StructureView::mouseReleaseEvent(QMouseEvent *) {
  dragging_ = false;
  drag_atom_ = false;
}
void StructureView::wheelEvent(QWheelEvent *e) {
  zoom_ =
      std::clamp(zoom_ * std::exp(e->angleDelta().y() / 1200.0), .02, 100.0);
  update();
}
void StructureView::mouseDoubleClickEvent(QMouseEvent *) { resetView(); }

QString bandTickLabel(const std::string &label) {
  auto names = QString::fromStdString(label).split(" | ");
  for (auto &name : names)
    if (name == "G" || name.compare("Gamma", Qt::CaseInsensitive) == 0 || name == "\\Gamma")
      name = QStringLiteral("Γ");
  return names.join(" | ");
}

PlotView::PlotView(QWidget *p) : QWidget(p) {
  setMinimumSize(360, 260);
  setMouseTracking(true);
}
QRectF PlotView::area() const {
  return QRectF(76, 28, std::max(1, width() - 108), std::max(1, height() - 92));
}
QPointF PlotView::map(double x, double y) const {
  const auto a = area();
  return {a.left() + (x - x0_) / (x1_ - x0_) * a.width(),
          a.bottom() - (y - y0_) / (y1_ - y0_) * a.height()};
}
void PlotView::setData(PlotData p) {
  preview_.reset();
  data_ = std::move(p);
  visible_.assign(data_.curves.size(), true);
  fit();
}
void PlotView::setCurveVisible(const std::string &name, bool visible) {
  for (std::size_t i = 0; i < data_.curves.size(); ++i)
    if (data_.curves[i].name == name) visible_[i] = visible;
  update();
}
void PlotView::showBandAxis(PlotData axis, bool preview) {
  const bool changed = preview != preview_.has_value();
  if (preview) {
    const bool rescale = changed || preview_->ticks != axis.ticks;
    preview_ = std::move(axis);
    if (rescale) fit();
    else update();
  } else {
    preview_.reset();
    data_.ticks = std::move(axis.ticks);
    if (changed) fit();
    else update();
  }
}
void PlotView::fit() {
  x0_ = y0_ = 1e100;
  x1_ = y1_ = -1e100;
  for (std::size_t c = 0; c < data().curves.size(); ++c)
    if (visible_[c]) {
      const auto &curve = data().curves[c];
      for (std::size_t i = 0; i < curve.x.size(); ++i) {
        const auto x = curve.x[i], y = curve.y[i];
        if (!std::isfinite(x) || !std::isfinite(y))
          continue;
        x0_ = std::min(x0_, x);
        x1_ = std::max(x1_, x);
        y0_ = std::min(y0_, y);
        y1_ = std::max(y1_, y);
      }
    }
  if (x1_ < x0_) {
    x0_ = y0_ = 0;
    x1_ = y1_ = 1;
  }
  if (x1_ - x0_ < 1e-14) {
    x0_ -= .5;
    x1_ += .5;
  }
  if (y1_ - y0_ < 1e-14) {
    y0_ -= .5;
    y1_ += .5;
  }
  const double padding = (y1_ - y0_) * .06;
  y0_ -= padding;
  y1_ += padding;
  if (!data().ticks.empty() && data().ticks.front().first < data().ticks.back().first) {
    x0_ = data().ticks.front().first;
    x1_ = data().ticks.back().first;
  }
  if (rangeChanged) rangeChanged(y0_, y1_);
  update();
}
bool PlotView::setEnergyRange(double minimum, double maximum) {
  if (!std::isfinite(minimum) || !std::isfinite(maximum) || minimum >= maximum) return false;
  y0_ = minimum;
  y1_ = maximum;
  if (rangeChanged) rangeChanged(y0_, y1_);
  update();
  return true;
}
void PlotView::paintEvent(QPaintEvent *) {
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  p.fillRect(rect(), QColor("#ffffff"));
  const auto a = area();
  p.setPen(QPen(QColor("#dce3ed"), 1));
  for (int i = 0; i <= 5; ++i) {
    double x = a.left() + a.width() * i / 5, y = a.top() + a.height() * i / 5;
    if (data().ticks.empty()) p.drawLine(QPointF(x, a.top()), QPointF(x, a.bottom()));
    p.drawLine(QPointF(a.left(), y), QPointF(a.right(), y));
    p.setPen(QColor("#536075"));
    p.drawText(QRectF(2, y - 10, 66, 20), Qt::AlignRight | Qt::AlignVCenter,
               QString::number(y1_ - (y1_ - y0_) * i / 5, 'g', 5));
    if (data().ticks.empty())
      p.drawText(QRectF(x - 38, a.bottom() + 8, 76, 20), Qt::AlignCenter,
                 QString::number(x0_ + (x1_ - x0_) * i / 5, 'g', 4));
    p.setPen(QColor("#dce3ed"));
  }
  p.save();
  p.setClipRect(a);
  if (y0_ <= 0 && y1_ >= 0) {
    p.setPen(QPen(QColor("#a0aabc"), 1, Qt::DashLine));
    p.drawLine(map(x0_, 0), map(x1_, 0));
  }
  for (const auto &tick : data().ticks)
    if (tick.first >= x0_ && tick.first <= x1_) {
      p.setPen(QPen(QColor("#d0d8e5"), 1, Qt::DashLine));
      p.drawLine(map(tick.first, y0_), map(tick.first, y1_));
    }
  for (std::size_t c = 0; c < data().curves.size(); ++c)
    if (visible_[c]) {
      const auto &curve = data().curves[c];
      p.setPen(QPen(curve.spin ? QColor("#d35e71") : QColor("#367fa8"), 1.35));
      QPainterPath path;
      bool first = true;
      for (std::size_t i = 0; i < curve.x.size(); ++i) {
        if (!std::isfinite(curve.x[i]) || !std::isfinite(curve.y[i])) {
          first = true;
          continue;
        }
        const auto q = map(curve.x[i], curve.y[i]);
        if (first) {
          path.moveTo(q);
          first = false;
        } else
          path.lineTo(q);
      }
      if (curve.x.size() == 1) {
        p.setBrush(p.pen().color());
        p.drawEllipse(map(curve.x.front(), curve.y.front()), 2.2, 2.2);
        p.setBrush(Qt::NoBrush);
      } else {
        p.drawPath(path);
      }
    }
  p.restore();
  p.setPen(QColor("#536075"));
  p.drawRect(a);
  for (const auto &tick : data().ticks)
    if (tick.first >= x0_ && tick.first <= x1_) {
      p.drawText(QRectF(map(tick.first, y0_).x() - 38, a.bottom() + 6, 76, 20),
                 Qt::AlignCenter, bandTickLabel(tick.second));
    }
  p.drawText(QRectF(a.left(), height() - 29, a.width(), 22), Qt::AlignCenter,
             QString::fromStdString(data().x_label));
  p.save();
  p.translate(18, a.center().y());
  p.rotate(-90);
  p.drawText(QRectF(-a.height() / 2, -12, a.height(), 24), Qt::AlignCenter,
             QString::fromStdString(data().y_label));
  p.restore();
}
void PlotView::wheelEvent(QWheelEvent *e) {
  const auto a = area();
  const double t = std::clamp((e->position().x() - a.left()) / a.width(), 0.0,
                              1.0),
               u = std::clamp((a.bottom() - e->position().y()) / a.height(),
                              0.0, 1.0),
               factor = std::exp(-e->angleDelta().y() / 1200.0),
               x = x0_ + t * (x1_ - x0_), y = y0_ + u * (y1_ - y0_);
  if (data().ticks.empty()) {
    x0_ = x + (x0_ - x) * factor;
    x1_ = x + (x1_ - x) * factor;
  }
  y0_ = y + (y0_ - y) * factor;
  y1_ = y + (y1_ - y) * factor;
  if (rangeChanged) rangeChanged(y0_, y1_);
  update();
}
void PlotView::mousePressEvent(QMouseEvent *e) { last_ = e->position(); }
void PlotView::mouseMoveEvent(QMouseEvent *e) {
  if (!e->buttons().testFlag(Qt::LeftButton))
    return;
  const auto d = e->position() - last_;
  last_ = e->position();
  double dx = d.x() / area().width() * (x1_ - x0_),
         dy = d.y() / area().height() * (y1_ - y0_);
  if (data().ticks.empty()) { x0_ -= dx; x1_ -= dx; }
  y0_ += dy;
  y1_ += dy;
  if (rangeChanged) rangeChanged(y0_, y1_);
  update();
}
void PlotView::mouseDoubleClickEvent(QMouseEvent *) { fit(); }
