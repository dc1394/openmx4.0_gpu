// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <QQuaternion>
#include <QWidget>
#include <functional>
#include <optional>
#include <openmx/desktop/model.hpp>

class StructureView : public QWidget {
public:
  explicit StructureView(QWidget *parent = nullptr);
  void setStructure(openmx::desktop::Structure structure,
                    bool editable = false);
  void setSurface(std::vector<openmx::desktop::Triangle> triangles);
  void clearSurface();
  std::size_t surfaceTriangleCount() const { return mesh_.size(); }
  void resetView();
  void setSelected(int atom);
  const openmx::desktop::Structure &structure() const { return structure_; }
  std::function<void(int)> selected;
  std::function<void(int, openmx::desktop::Vec3)> moved;

protected:
  void paintEvent(QPaintEvent *) override;
  void mousePressEvent(QMouseEvent *) override;
  void mouseMoveEvent(QMouseEvent *) override;
  void mouseReleaseEvent(QMouseEvent *) override;
  void wheelEvent(QWheelEvent *) override;
  void mouseDoubleClickEvent(QMouseEvent *) override;

private:
  struct Projection {
    QPointF p;
    double depth = 0;
  };
  Projection project(openmx::desktop::Vec3 p) const;
  openmx::desktop::Vec3 rotated(openmx::desktop::Vec3 p) const;
  int pick(QPointF p) const;
  openmx::desktop::Structure structure_;
  std::vector<openmx::desktop::Triangle> mesh_;
  std::vector<std::pair<std::size_t, std::size_t>> bonds_;
  QQuaternion rotation_;
  openmx::desktop::Vec3 center_;
  double scale_ = 50, zoom_ = 1;
  QPointF pan_, last_;
  int selected_ = -1;
  bool editable_ = false, drag_atom_ = false, dragging_ = false;
};

QString bandTickLabel(const std::string &label);

class PlotView : public QWidget {
public:
  explicit PlotView(QWidget *parent = nullptr);
  void setData(openmx::desktop::PlotData data);
  void showBandAxis(openmx::desktop::PlotData axis, bool preview);
  const openmx::desktop::PlotData &data() const { return preview_ ? *preview_ : data_; }
  void setCurveVisible(const std::string &name, bool visible);
  void fit();
  bool setEnergyRange(double minimum, double maximum);
  std::function<void(double, double)> rangeChanged;

protected:
  void paintEvent(QPaintEvent *) override;
  void wheelEvent(QWheelEvent *) override;
  void mousePressEvent(QMouseEvent *) override;
  void mouseMoveEvent(QMouseEvent *) override;
  void mouseDoubleClickEvent(QMouseEvent *) override;

private:
  QRectF area() const;
  QPointF map(double x, double y) const;
  openmx::desktop::PlotData data_;
  std::optional<openmx::desktop::PlotData> preview_;
  std::vector<bool> visible_;
  double x0_ = 0, x1_ = 1, y0_ = 0, y1_ = 1;
  QPointF last_;
};
