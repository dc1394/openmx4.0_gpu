// SPDX-License-Identifier: GPL-3.0-or-later
#include "mainwindow.hpp"
#include <QAction>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QCoreApplication>
#include <QDateTime>
#include <QDesktopServices>
#include <QDir>
#include <QDoubleSpinBox>
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QFutureWatcher>
#include <QGroupBox>
#include <QHeaderView>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenuBar>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSaveFile>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSlider>
#include <QSpinBox>
#include <QSplitter>
#include <QStandardPaths>
#include <QStatusBar>
#include <QTabWidget>
#include <QTableWidget>
#include <QTextCursor>
#include <QToolBar>
#include <QToolBox>
#include <QUrl>
#include <QUuid>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>
#include <fstream>
#include <map>
#include <openmx/desktop/species_defaults.hpp>
#include <openmx/desktop/surface.hpp>
#include <set>
#include <sstream>

using namespace openmx::desktop;
namespace {
QString readText(const QString &path, qint64 max = 16000000) {
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly) || f.size() > max)
    throw std::runtime_error("Cannot open file, or file is too large.");
  return QString::fromUtf8(f.readAll());
}
void writeFile(const QString &path, const QByteArray &bytes) {
  QSaveFile f(path);
  if (!f.open(QIODevice::WriteOnly) || f.write(bytes) != bytes.size() ||
      !f.commit())
    throw std::runtime_error("Cannot save file.");
}
QWidget *makeScroll(QWidget *content) {
  auto *s = new QScrollArea;
  s->setWidget(content);
  s->setWidgetResizable(true);
  s->setFrameShape(QFrame::NoFrame);
  return s;
}
QStringList nonempty(const QString &text) {
  QStringList rows;
  for (const auto &l : text.split('\n'))
    if (!tokens(l.toStdString()).empty())
      rows << l;
  return rows;
}
QString scalarText(QWidget *w) {
  if (auto *c = qobject_cast<QComboBox *>(w))
    return c->currentText();
  if (auto *b = qobject_cast<QCheckBox *>(w))
    return b->isChecked() ? "on" : "off";
  return qobject_cast<QLineEdit *>(w)->text();
}
bool on(const std::string &s) {
  auto t = openmx::desktop::lower(s);
  return t == "on" || t == "yes" || t == "true" || t == "1";
}
QTableWidgetItem *item(const QString &s) { return new QTableWidgetItem(s); }
QString tableText(QTableWidget *table, int r, int c) {
  auto *v = table->item(r, c);
  return v ? v->text().trimmed() : QString();
}
} // namespace
MainWindow::MainWindow(QWidget *parent) : QMainWindow(parent), runner_(this) {
  resize(1540, 960);
  setWindowTitle(QString::fromUtf8("OpenMX Desktop — Windows 開発版"));
  buildUi();
  runner_.output = [this](const QString &text) { appendLog(text); };
  runner_.finished = [this](int code, bool stopped, bool complete) {
    poll_.stop();
    stop_->setEnabled(false);
    updateRuntimeStatus();
    appendLog(QString::fromUtf8("\n計算プロセス終了: ") +
              QString::number(code) +
              (stopped ? QString::fromUtf8("（停止しました）") : QString()));
    status_->setText(runner_.resultMessage());
    scanResults(runner_.directory());
    refreshTrajectory();
    if (!stopped && trajectory_ && trajectory_->size() > 0) {
      frames_->setValue(frames_->maximum());
      views_->setCurrentIndex(0);
    }
    if (complete && !stopped) {
      const auto metadata =
          runner_.directory() + "/" + runner_.systemName() + ".Dos.val";
      if (QFileInfo::exists(metadata))
        generateDos(metadata);
    }
  };
  connect(&animation_, &QTimer::timeout, this, [this] {
    if (frames_->maximum() > 0) {
      follow_->setChecked(false);
      frames_->setValue(
          frames_->value() >= frames_->maximum() ? 0 : frames_->value() + 1);
    }
  });
  animation_.setInterval(100);
  connect(&poll_, &QTimer::timeout, this, [this] { refreshTrajectory(); });
  poll_.setInterval(1500);
  parseDelay_.setSingleShot(true);
  parseDelay_.setInterval(450);
  connect(&parseDelay_, &QTimer::timeout, this, [this] { updateFromText(); });
  connect(raw_, &QPlainTextEdit::textChanged, this, [this] {
    if (!updating_) {
      modified_ = true;
      geometryValid_ = false;
      structureView_->setStructure({}, false);
      parseDelay_.start();
      updateRuntimeStatus();
    }
  });
  const auto examples =
      QCoreApplication::applicationDirPath() + "/examples/Methane.dat";
  if (QFileInfo::exists(examples))
    openInput(examples);
  else
    updateRuntimeStatus();
}
MainWindow::~MainWindow() {
  if (cancellation_)
    cancellation_->store(true);
}
void MainWindow::showError(const QString &text) {
  status_->setText(text);
  QMessageBox::warning(this, QString::fromUtf8("OpenMX Desktop"), text);
}
void MainWindow::appendLog(const QString &text) {
  QTextCursor cursor(log_->document());
  cursor.movePosition(QTextCursor::End);
  cursor.insertText(text);
  log_->setTextCursor(cursor);
}
QLineEdit *MainWindow::addText(QFormLayout *form, const QString &key,
                               const QString &label, const QString &fallback) {
  auto *field = new QLineEdit;
  field->setPlaceholderText(fallback);
  fields_[key] = field;
  defaults_[key] = fallback;
  form->addRow(label, field);
  connect(field, &QLineEdit::editingFinished, this, [this, key, field] {
    if (!updating_ && !field->text().trimmed().isEmpty())
      editScalar(key, field->text().trimmed());
  });
  return field;
}
QComboBox *MainWindow::addChoice(QFormLayout *form, const QString &key,
                                 const QString &label,
                                 const QStringList &choices,
                                 const QString &fallback) {
  auto *field = new QComboBox;
  field->addItems(choices);
  field->setEditable(true);
  fields_[key] = field;
  defaults_[key] = fallback;
  form->addRow(label, field);
  connect(field, qOverload<int>(&QComboBox::activated), this,
          [this, key, field] {
            if (!updating_)
              editScalar(key, field->currentText());
          });
  connect(field->lineEdit(), &QLineEdit::editingFinished, this,
          [this, key, field] {
            if (!updating_ && !field->currentText().isEmpty())
              editScalar(key, field->currentText());
          });
  return field;
}
QCheckBox *MainWindow::addCheck(QFormLayout *form, const QString &key,
                                const QString &label) {
  auto *field = new QCheckBox;
  fields_[key] = field;
  defaults_[key] = "off";
  form->addRow(label, field);
  connect(field, &QCheckBox::toggled, this, [this, key](bool checked) {
    if (!updating_)
      editScalar(key, checked ? "on" : "off");
  });
  return field;
}
QWidget *MainWindow::blockEditor(const QString &key, const QString &label) {
  auto *group = new QGroupBox(label);
  auto *layout = new QVBoxLayout(group);
  auto *text = new QPlainTextEdit;
  text->setMaximumHeight(140);
  text->setFont(QFont("Consolas", 10));
  auto *apply = new QPushButton(QString::fromUtf8("入力へ反映"));
  layout->addWidget(text);
  layout->addWidget(apply);
  blocks_[key] = text;
  connect(apply, &QPushButton::clicked, this,
          [this, key, text] { applyBlock(key, text); });
  return group;
}
void MainWindow::buildUi() {
  setStyleSheet("QMainWindow{background:#edf1f6} "
                "QToolBar{background:#fff;spacing:8px;padding:7px;border-"
                "bottom:1px solid #dce2eb} "
                "QGroupBox{font-weight:600;margin-top:12px;padding-top:8px} "
                "QGroupBox::title{subcontrol-origin:margin;left:8px} "
                "QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox{min-height:24px} "
                "QPushButton{padding:5px 10px} QTabBar::tab{padding:8px 14px} "
                "QTableWidget{gridline-color:#e2e7ef} ");
  auto *file = menuBar()->addMenu(QString::fromUtf8("ファイル"));
  auto *open = file->addAction(QString::fromUtf8("OpenMX入力を開く…"));
  open->setShortcut(QKeySequence::Open);
  connect(open, &QAction::triggered, this, [this] {
    auto p = QFileDialog::getOpenFileName(this, QString::fromUtf8("OpenMX入力"),
                                          {}, "OpenMX (*.dat);;All files (*)");
    if (!p.isEmpty())
      openInput(p);
  });
  connect(file->addAction(QString::fromUtf8("CIF・XYZから構造を取り込む…")),
          &QAction::triggered, this, [this] { importStructure(); });
  auto *save = file->addAction(QString::fromUtf8("入力を保存"));
  save->setShortcut(QKeySequence::Save);
  connect(save, &QAction::triggered, this, [this] { saveInput(); });
  connect(file->addAction(QString::fromUtf8("名前を付けて入力を保存…")),
          &QAction::triggered, this, [this] { saveInput(true); });
  file->addSeparator();
  connect(file->addAction(QString::fromUtf8("表示中の構造をXYZで保存…")),
          &QAction::triggered, this, [this] { exportStructure(false); });
  connect(file->addAction(QString::fromUtf8("表示中の構造をCIFで保存…")),
          &QAction::triggered, this, [this] { exportStructure(true); });
  auto *examples = file->addMenu(QString::fromUtf8("計算例"));
  const std::pair<const char *, const char *> samples[] = {
    {"メタン：SCF", "Methane.dat"}, {"水：構造最適化", "H2O.dat"},
    {"水：NVE分子動力学", "H2O_NVE.dat"}, {"水：NVT分子動力学", "H2O_NVT.dat"},
    {"シリコン：NPT分子動力学", "Si_NPT.dat"}};
  for (auto [label, name] : samples)
    connect(examples->addAction(QString::fromUtf8(label)), &QAction::triggered, this, [this, name] {
      openInput(QCoreApplication::applicationDirPath() + "/examples/" + name);
    });
  if (QFileInfo::exists(QCoreApplication::applicationDirPath()+"/runtime/cuda-candidate.json"))
    connect(file->addAction(QString::fromUtf8("CUDAの実機検証…")), &QAction::triggered, this, [this] {
      if (runner_.running()) { showError(QString::fromUtf8("実行中の計算が終わってからGPUを検証してください。")); return; }
      auto *check = new QProcess(this);
      connect(check,qOverload<int,QProcess::ExitStatus>(&QProcess::finished),this,[this,check](int,QProcess::ExitStatus){
        runner_.reloadManifest(); updateRuntimeStatus(); check->deleteLater();
      });
      connect(check,&QProcess::errorOccurred,this,[this,check](QProcess::ProcessError error){
        if(error==QProcess::FailedToStart){ showError(check->errorString()); check->deleteLater(); }
      });
      check->start(QCoreApplication::applicationFilePath(),{"--check-cuda"});
    });
  auto *result = menuBar()->addMenu(QString::fromUtf8("結果"));
  connect(result->addAction(QString::fromUtf8("DOS・PDOSを生成…")),
          &QAction::triggered, this, [this] { generateDos(); });
  connect(result->addAction(QString::fromUtf8("結果ファイルを開く…")),
          &QAction::triggered, this, [this] {
            auto p = QFileDialog::getOpenFileName(
                this, QString::fromUtf8("計算結果"), resultsDir_,
                "OpenMX results (*.Band *.md *.xyz *.cube *.cub *.frmsf "
                "*.Gaussian *.Tetrahedron *.Histgram);;All files (*)");
            if (!p.isEmpty())
              openResult(p);
          });
  connect(result->addAction(QString::fromUtf8("結果フォルダーを開く…")),
          &QAction::triggered, this, [this] {
            auto p = QFileDialog::getExistingDirectory(
                this, QString::fromUtf8("結果フォルダー"), resultsDir_);
            if (!p.isEmpty())
              scanResults(p);
          });
  connect(result->addAction(QString::fromUtf8("3D表示をPNGで保存…")),
          &QAction::triggered, this, [this] {
            auto p = QFileDialog::getSaveFileName(
                this, QString::fromUtf8("3D画像"), {}, "PNG (*.png)");
            if (!p.isEmpty() && !structureView_->grab().save(p))
              showError(QString::fromUtf8("画像を保存できません。"));
          });
  auto *help = menuBar()->addMenu(QString::fromUtf8("情報"));
  connect(help->addAction(QString::fromUtf8("このビルドの状態")),
          &QAction::triggered, this, [this] {
            QMessageBox::information(
                this, "OpenMX Desktop",
                QString::fromUtf8("Windows向けC++/Qt開発版\n\n") +
                    runner_.runtimeProblem(backend_->currentIndex() == 1,
                                           ranks_->value()) +
                    QString::fromUtf8(
                        "\n\n計算本体の検証完了までは、計算可能な配布版として扱"
                        "わないでください。\nGPL-3.0-or-later"));
          });
  auto *toolbar = addToolBar(QString::fromUtf8("計算"));
  toolbar->setMovable(false);
  toolbar->addAction(open);
  toolbar->addAction(save);
  toolbar->addSeparator();
  backend_ = new QComboBox;
  backend_->addItems({"CPU", "NVIDIA CUDA"});
  toolbar->addWidget(backend_);
  toolbar->addWidget(new QLabel(" MPI "));
  ranks_ = new QSpinBox;
  ranks_->setRange(1, 4096);
  ranks_->setValue(1);
  toolbar->addWidget(ranks_);
  toolbar->addWidget(new QLabel(" OpenMP "));
  threads_ = new QSpinBox;
  threads_->setRange(1, 1024);
  threads_->setValue(8);
  toolbar->addWidget(threads_);
  toolbar->addWidget(new QLabel(" GPU IDs "));
  devices_ = new QLineEdit("0");
  devices_->setMaximumWidth(100);
  toolbar->addWidget(devices_);
  run_ = new QPushButton(QString::fromUtf8("計算開始"));
  stop_ = new QPushButton(QString::fromUtf8("停止"));
  stop_->setEnabled(false);
  toolbar->addWidget(run_);
  toolbar->addWidget(stop_);
  connect(run_, &QPushButton::clicked, this, [this] { run(); });
  connect(stop_, &QPushButton::clicked, this, [this] {
    runner_.stop();
    if (postProcess_)
      postProcess_->kill();
  });
  connect(backend_, qOverload<int>(&QComboBox::currentIndexChanged), this,
          [this] { updateRuntimeStatus(); });
  connect(ranks_, qOverload<int>(&QSpinBox::valueChanged), this,
          [this] { updateRuntimeStatus(); });
  connect(devices_, &QLineEdit::textChanged, this, [this] { updateRuntimeStatus(); });
  auto *central = new QWidget;
  auto *layout = new QVBoxLayout(central);
  layout->setContentsMargins(10, 8, 10, 8);
  runtime_ = new QLabel;
  runtime_->setWordWrap(true);
  runtime_->setStyleSheet("background:#fff1d2;color:#70531e;padding:9px;border:"
                          "1px solid #ebd5a4;border-radius:4px");
  layout->addWidget(runtime_);
  auto *split = new QSplitter;
  layout->addWidget(split, 1);
  auto *settings = new QTabWidget;
  settings->setMinimumWidth(390);
  settings->setMaximumWidth(760);
  split->addWidget(settings);
  auto *options = new QWidget;
  auto *optLayout = new QVBoxLayout(options);
  auto *toolbox = new QToolBox;
  optLayout->addWidget(toolbox);
  auto *scf = new QWidget;
  auto *scfLayout = new QVBoxLayout(scf);
  auto *scfForm = new QFormLayout;
  scfLayout->addLayout(scfForm);
  addText(scfForm, "System.Name", QString::fromUtf8("計算名"), "openmx");
  addChoice(scfForm, "scf.XcType", QString::fromUtf8("交換相関"),
            {"GGA-PBE", "LDA", "LSDA-CA", "LSDA-PW", "HSE06", "PBE0"},
            "GGA-PBE");
  auto *potentialHint = new QLabel(QString::fromUtf8(
      "LDA/LSDA: CA、PBE/PBE0/HSE06: PBEの擬ポテンシャルへ自動切り替え"));
  potentialHint->setWordWrap(true);
  scfForm->addRow(potentialHint);
  addChoice(scfForm, "scf.SpinPolarization",
            QString::fromUtf8("磁性（off / on / NC）"), {"off", "on", "NC"},
            "off");
  addCheck(scfForm, "scf.SpinOrbit.Coupling", "SOC");
  addCheck(scfForm, "scf.Hubbard.U", "DFT+U");
  addChoice(scfForm, "scf.Hubbard.Occupation",
            QString::fromUtf8("U占有数の定義"), {"dual", "on-site", "full"},
            "dual");
  addText(scfForm, "scf.energycutoff", "Cutoff (Ry)", "150");
  addText(scfForm, "scf.Kgrid", QString::fromUtf8("SCF kメッシュ"), "1 1 1");
  addChoice(scfForm, "scf.EigenvalueSolver", QString::fromUtf8("ソルバー"),
            {"Cluster", "Band", "DC", "DC-LNO", "Krylov"}, "Cluster");
  addChoice(
      scfForm, "scf.eigen.lib", QString::fromUtf8("対角化"),
      {"scalapack", "elpa2", "elpa1", "lapack", "gpusolver", "gpusolver2", "gpusolver3"},
      "scalapack");
  addText(scfForm, "scf.maxIter", QString::fromUtf8("最大SCF回数"), "100");
  addText(scfForm, "scf.criterion", QString::fromUtf8("SCF収束値 (Ha)"),
          "1e-6");
  addText(scfForm, "scf.ElectronicTemperature",
          QString::fromUtf8("電子温度 (K)"), "300");
  addChoice(scfForm, "scf.Mixing.Type", QString::fromUtf8("混合"),
            {"Rmm-Diis", "Rmm-Diisk", "Simple", "Kerker", "Gr-Pulay"},
            "Rmm-Diis");
  addText(scfForm, "scf.Init.Mixing.Weight", QString::fromUtf8("初期混合率"),
          "0.1");
  addText(scfForm, "scf.Mixing.History", QString::fromUtf8("混合履歴数"), "5");
  scfLayout->addWidget(
      blockEditor("Hubbard.U.values",
                  QString::fromUtf8("U値 (eV)：元素 s0 値 s1 値 p0 値 …")));
  auto *hybrid = new QGroupBox(QString::fromUtf8("HSE06 / PBE0"));
  auto *hf = new QFormLayout(hybrid);
  addText(hf, "scf.exx.alpha", QString::fromUtf8("厳密交換の割合"), "0.25");
  addText(hf, "scf.exx.omega", QString::fromUtf8("HSE遮蔽 ω (bohr⁻¹)"), "0.11");
  addText(hf, "scf.exx.outer.maxIter", QString::fromUtf8("最大外側反復"), "30");
  addText(hf, "scf.exx.outer.criterion", QString::fromUtf8("外側収束値 (Ha)"),
          "1e-6");
  addText(hf, "scf.exx.abf.pca", QString::fromUtf8("ABF PCA閾値"), "1e-4");
  scfLayout->addWidget(hybrid);
  scfLayout->addStretch();
  toolbox->addItem(makeScroll(scf), QString::fromUtf8("SCF・磁性・汎関数"));
  auto *dynamics = new QWidget;
  auto *dl = new QVBoxLayout(dynamics);
  auto *df = new QFormLayout;
  dl->addLayout(df);
  addChoice(df, "MD.Type", QString::fromUtf8("計算の種類"),
            {"NOMD",     "Opt",          "EF",        "BFGS",      "RF",
             "DIIS",     "Opt_LBFGS",    "OptC1",     "OptC2",     "OptC3",
             "OptC4",    "OptC5",        "OptC6",     "OptC7",     "RFC1",
             "RFC2",     "RFC3",         "RFC4",      "RFC5",      "RFC6",
             "RFC7",     "NVE",          "NVT_NH",    "NVT_VS",    "NVT_VS2",
             "NVT_VS4",  "NVT_Langevin", "NPT_NH_PR", "NPT_NH_WV", "NPT_VS_PR",
             "NPT_VS_WV"},
            "NOMD");
  addText(df, "MD.maxIter", QString::fromUtf8("最大ステップ数"), "1");
  addText(df, "MD.TimeStep", QString::fromUtf8("時間刻み (fs)"), "0.5");
  addText(df, "MD.Opt.criterion", QString::fromUtf8("力の収束値 (Ha/bohr)"),
          "0.0003");
  addCheck(df, "scf.stress.tensor", QString::fromUtf8("応力テンソル"));
  addText(df, "NH.Mass.HeatBath", QString::fromUtf8("熱浴の質量（入力値）"),
          "20");
  addText(df, "NPT.Mass.Barostat",
          QString::fromUtf8("バロスタット質量（入力値）"), "0");
  dl->addWidget(blockEditor(
      "MD.TempControl",
      QString::fromUtf8(
          "温度スケジュール：NH/Langevinは step K、VSは step 間隔 K 比率")));
  dl->addWidget(blockEditor("MD.CellPressureControl",
                            QString::fromUtf8("圧力スケジュール：step GPa")));
  dl->addWidget(
      blockEditor("MD.Fixed.Cell.Vectors",
                  QString::fromUtf8("格子ベクトルの拘束（OpenMX形式）")));
  dl->addWidget(new QLabel(
      QString::fromUtf8("原子ごとの固定軸は「構造」タブで設定します。\nNOMD: "
                        "SCF、Opt/RF等: 構造最適化、OptC/RFC: 格子最適化")));
  dl->addStretch();
  toolbox->addItem(makeScroll(dynamics),
                   QString::fromUtf8("構造最適化・第一原理MD"));
  auto *outputs = new QWidget;
  auto *ol = new QVBoxLayout(outputs);
  auto *of = new QFormLayout;
  ol->addLayout(of);
  dosWidth_ = new QDoubleSpinBox;
  dosWidth_->setRange(.001, 10);
  dosWidth_->setDecimals(4);
  dosWidth_->setValue(.1);
  dosWidth_->setSuffix(" eV");
  of->addRow(QString::fromUtf8("DOS後処理のGaussian幅"), dosWidth_);
  pdosAtoms_ = new QLineEdit;
  pdosAtoms_->setPlaceholderText(QString::fromUtf8("空欄: 全原子、例: 1 2 5"));
  of->addRow(QString::fromUtf8("PDOSの原子番号"), pdosAtoms_);
  addCheck(of, "Band.dispersion", QString::fromUtf8("バンド分散を出力"));
  addCheck(of, "Dos.fileout", QString::fromUtf8("DOS用データを出力"));
  addCheck(of, "DosGauss.fileout",
           QString::fromUtf8("Gaussian DOS用データを出力"));
  addCheck(of, "FermiSurfer.fileout", QString::fromUtf8("フェルミ面を出力"));
  addCheck(of, "MO.fileout", QString::fromUtf8("分子軌道をCube出力"));
  addText(of, "Dos.Kgrid", QString::fromUtf8("DOS / フェルミ面 kメッシュ"),
          "10 10 10");
  addText(of, "Dos.Erange", QString::fromUtf8("DOS範囲 (eV、EF基準)"),
          "-10 10");
  addText(of, "num.HOMOs", QString::fromUtf8("出力する占有軌道数"), "1");
  addText(of, "num.LUMOs", QString::fromUtf8("出力する非占有軌道数"), "1");
  ol->addWidget(blockEditor(
      "Band.kpath",
      QString::fromUtf8("バンド経路：点数 k始点(3) k終点(3) 始点名 終点名")));
  ol->addWidget(
      blockEditor("MO.kpoint", QString::fromUtf8("軌道のk点：kx ky kz")));
  ol->addWidget(new QLabel(QString::fromUtf8(
      "k点は逆格子ベクトルを基準に指定します。\nNC/"
      "SOCのバンドはスピノル状態です。up/downの二分割にはしません。")));
  ol->addStretch();
  toolbox->addItem(makeScroll(outputs),
                   QString::fromUtf8("バンド・DOS・フェルミ面・軌道出力"));
  settings->addTab(options, QString::fromUtf8("設定"));
  auto *geometry = new QWidget;
  auto *gl = new QVBoxLayout(geometry);
  gl->addWidget(new QLabel(QString::fromUtf8(
      "原子座標・格子はÅで表示します。up/downは初期電子数です。")));
  species_ = new QTableWidget(0, 4);
  species_->setHorizontalHeaderLabels({"Species", "PAO basis", "VPS", "Mass"});
  species_->horizontalHeader()->setSectionResizeMode(
      QHeaderView::ResizeToContents);
  species_->setMaximumHeight(160);
  gl->addWidget(species_);
  auto *standardBasis =
      new QPushButton(QString::fromUtf8("Standard基底を適用"));
  standardBasis->setToolTip(
      QString::fromUtf8("OpenMX公式推奨表のStandard欄を、現在のVPSのH/"
                        "S区分に合わせて適用します。"));
  gl->addWidget(standardBasis);
  connect(standardBasis, &QPushButton::clicked, this, [this] {
    try {
      Document d(raw_->toPlainText().toStdString());
      d.apply_standard_bases();
      replaceText(d.text());
    } catch (const std::exception &error) {
      showError(QString::fromUtf8(error.what()));
    }
  });
  cell_ = new QTableWidget(3, 3);
  cell_->setHorizontalHeaderLabels({"x (Å)", "y (Å)", "z (Å)"});
  cell_->setVerticalHeaderLabels({"a₁", "a₂", "a₃"});
  cell_->setMaximumHeight(135);
  cell_->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
  gl->addWidget(cell_);
  atoms_ = new QTableWidget(0, 15);
  atoms_->setHorizontalHeaderLabels({"#", "Species", "x (Å)", "y (Å)", "z (Å)",
                                     "up", "down", "θ spin", "φ spin",
                                     "θ orbital", "φ orbital", "NC constraint",
                                     "Fix X", "Fix Y", "Fix Z"});
  atoms_->horizontalHeader()->setSectionResizeMode(
      QHeaderView::ResizeToContents);
  gl->addWidget(atoms_, 1);
  auto *geometryButtons = new QHBoxLayout;
  gl->addLayout(geometryButtons);
  auto *apply = new QPushButton(QString::fromUtf8("構造を入力へ反映"));
  geometryButtons->addWidget(apply);
  connect(apply, &QPushButton::clicked, this, [this] { applyStructure(); });
  auto *add = new QPushButton(QString::fromUtf8("原子追加"));
  geometryButtons->addWidget(add);
  connect(add, &QPushButton::clicked, this, [this] {
    try {
      auto s = Document(raw_->toPlainText().toStdString()).structure();
      QStringList names;
      for (const auto &sp : s.species)
        names << QString::fromStdString(sp.name);
      bool ok = false;
      auto name = QInputDialog::getItem(this, QString::fromUtf8("原子追加"),
                                        "Species", names, 0, false, &ok);
      if (!ok)
        return;
      Atom a;
      for (const auto &old : s.atoms)
        if (QString::fromStdString(old.species) == name) {
          a = old;
          break;
        }
      a.position = {};
      s.atoms.push_back(a);
      populateStructure(s);
      status_->setText(QString::fromUtf8(
          "追加した原子の座標と電子数を編集し、構造を反映してください。"));
    } catch (const std::exception &e) {
      showError(QString::fromUtf8(e.what()));
    }
  });
  auto *remove = new QPushButton(QString::fromUtf8("選択原子を削除"));
  geometryButtons->addWidget(remove);
  connect(remove, &QPushButton::clicked, this, [this] {
    if (atoms_->currentRow() >= 0)
      atoms_->removeRow(atoms_->currentRow());
  });
  auto *repeat = new QPushButton(QString::fromUtf8("スーパーセル"));
  gl->addWidget(repeat);
  connect(repeat, &QPushButton::clicked, this, [this] {
    bool ok = false;
    auto text = QInputDialog::getText(this, QString::fromUtf8("スーパーセル"),
                                      QString::fromUtf8("a₁ a₂ a₃の繰り返し数"),
                                      QLineEdit::Normal, "2 2 2", &ok);
    if (!ok)
      return;
    try {
      const auto t = tokens(text.toStdString());
      if (t.size() != 3)
        throw std::runtime_error("Enter three positive integers.");
      std::array<int, 3> n{};
      for (std::size_t i = 0; i < 3; ++i) {
        double v = number(t[i]);
        if (v != std::floor(v) || v < 1 || v > 100)
          throw std::runtime_error("Invalid repeat count.");
        n[i] = int(v);
      }
      Document d(raw_->toPlainText().toStdString());
      d.set_structure(supercell(d.structure(), n));
      replaceText(d.text(), true);
    } catch (const std::exception &e) {
      showError(QString::fromUtf8(e.what()));
    }
  });
  settings->addTab(geometry, QString::fromUtf8("構造"));
  raw_ = new QPlainTextEdit;
  raw_->setFont(QFont("Consolas", 10));
  settings->addTab(raw_, QString::fromUtf8("入力テキスト"));
  views_ = new QTabWidget;
  split->addWidget(views_);
  split->setSizes({470, 1030});
  auto *structurePage = new QWidget;
  auto *sl = new QVBoxLayout(structurePage);
  sl->setContentsMargins(0, 0, 0, 0);
  structureView_ = new StructureView;
  sl->addWidget(structureView_, 1);
  auto *playback = new QHBoxLayout;
  auto *play = new QPushButton(QString::fromUtf8("再生 / 一時停止"));
  playback->addWidget(play);
  frames_ = new QSlider(Qt::Horizontal);
  frames_->setRange(0, 0);
  playback->addWidget(frames_, 1);
  follow_ = new QCheckBox(QString::fromUtf8("最新ステップ"));
  follow_->setChecked(true);
  playback->addWidget(follow_);
  auto *speed = new QSpinBox;
  speed->setRange(1, 60);
  speed->setValue(10);
  speed->setSuffix(" fps");
  playback->addWidget(speed);
  sl->addLayout(playback);
  frameInfo_ = new QLabel(QString::fromUtf8("入力構造"));
  sl->addWidget(frameInfo_);
  connect(play, &QPushButton::clicked, this, [this] {
    animation_.isActive() ? animation_.stop() : animation_.start();
  });
  connect(speed, qOverload<int>(&QSpinBox::valueChanged), this,
          [this](int fps) { animation_.setInterval(1000 / fps); });
  connect(frames_, &QSlider::valueChanged, this,
          [this](int i) { showFrame(i); });
  connect(frames_, &QSlider::sliderMoved, this,
          [this] { follow_->setChecked(false); });
  auto *displayButtons = new QHBoxLayout;
  auto *initial = new QPushButton(QString::fromUtf8("入力構造を表示"));
  displayButtons->addWidget(initial);
  connect(initial, &QPushButton::clicked, this, [this] {
    animation_.stop();
    cube_.reset();
    fermi_.reset();
    structureView_->clearSurface();
    updateFromText(true);
    frameInfo_->setText(QString::fromUtf8("入力構造"));
  });
  auto *adopt = new QPushButton(QString::fromUtf8("表示中の構造を入力に採用"));
  displayButtons->addWidget(adopt);
  connect(adopt, &QPushButton::clicked, this, [this] {
    try {
      Document d(raw_->toPlainText().toStdString());
      auto s = d.structure();
      const auto &displayed = structureView_->structure();
      if (s.atoms.size() != displayed.atoms.size())
        throw std::runtime_error(
            "The displayed atom count differs from the input.");
      for (std::size_t i = 0; i < s.atoms.size(); ++i) {
        if (s.atoms[i].element != displayed.atoms[i].element)
          throw std::runtime_error(
              "Displayed atom order differs from the input.");
        s.atoms[i].position = displayed.atoms[i].position;
      }
      s.cell = displayed.cell;
      s.periodic = displayed.periodic;
      d.set_structure(s);
      replaceText(d.text(), true);
    } catch (const std::exception &e) {
      showError(QString::fromUtf8(e.what()));
    }
  });
  sl->addLayout(displayButtons);
  auto *surf = new QHBoxLayout;
  surf->addWidget(new QLabel("MO |ψ| isovalue"));
  iso_ = new QDoubleSpinBox;
  iso_->setDecimals(6);
  iso_->setRange(.000001, 100);
  iso_->setSingleStep(.005);
  iso_->setValue(.03);
  surf->addWidget(iso_);
  surf->addWidget(new QLabel("FS band"));
  surfaceBand_ = new QSpinBox;
  surfaceBand_->setRange(1, 1);
  surf->addWidget(surfaceBand_);
  fermiShift_ = new QDoubleSpinBox;
  fermiShift_->setDecimals(4);
  fermiShift_->setRange(-100, 100);
  fermiShift_->setSuffix(" eV");
  surf->addWidget(fermiShift_);
  firstBz_ = new QCheckBox(QString::fromUtf8("第一BZ"));
  firstBz_->setChecked(true);
  surf->addWidget(firstBz_);
  auto *render = new QPushButton(QString::fromUtf8("等値面を更新"));
  surf->addWidget(render);
  connect(render, &QPushButton::clicked, this, [this] { generateSurface(); });
  auto *cancel = new QPushButton(QString::fromUtf8("中断"));
  surf->addWidget(cancel);
  connect(cancel, &QPushButton::clicked, this, [this] {
    surfacePending_ = false;
    if (cancellation_)
      cancellation_->store(true);
  });
  sl->addLayout(surf);
  surfaceInfo_ = new QLabel(QString::fromUtf8(
      "分子軌道は正負のψを色分けします。|ψ|²の表示ではありません。"));
  surfaceInfo_->setWordWrap(true);
  sl->addWidget(surfaceInfo_);
  views_->addTab(structurePage, QString::fromUtf8("3D構造・軌跡・等値面"));
  const auto plotPage = [this](PlotView *&view, QListWidget *&legend,
                               bool dos) {
    auto *page = new QWidget;
    auto *pl = new QVBoxLayout(page);
    auto *row = new QHBoxLayout;
    view = new PlotView;
    legend = new QListWidget;
    legend->setMaximumWidth(220);
    row->addWidget(view, 1);
    row->addWidget(legend);
    pl->addLayout(row, 1);
    auto *buttons = new QHBoxLayout;
    auto *fit = new QPushButton(QString::fromUtf8("全体表示"));
    buttons->addWidget(fit);
    connect(fit, &QPushButton::clicked, view, [view] { view->fit(); });
    auto *csv = new QPushButton("CSV");
    buttons->addWidget(csv);
    connect(csv, &QPushButton::clicked, this, [this, view] {
      auto name = QFileDialog::getSaveFileName(this, "CSV", {}, "CSV (*.csv)");
      if (name.isEmpty())
        return;
      try {
        std::ostringstream s;
        write_plot_csv(s, view->data());
        writeFile(name, QByteArray::fromStdString(s.str()));
      } catch (const std::exception &e) {
        showError(QString::fromUtf8(e.what()));
      }
    });
    auto *png = new QPushButton("PNG");
    buttons->addWidget(png);
    connect(png, &QPushButton::clicked, this, [this, view] {
      auto name = QFileDialog::getSaveFileName(this, "PNG", {}, "PNG (*.png)");
      if (!name.isEmpty() && !view->grab().save(name))
        showError(QString::fromUtf8("画像を保存できません。"));
    });
    buttons->addStretch();
    pl->addLayout(buttons);
    connect(legend, &QListWidget::itemChanged, this,
            [view, legend](QListWidgetItem *i) {
              view->setCurveVisible(legend->row(i),
                                    i->checkState() == Qt::Checked);
            });
    if (dos)
      pl->addWidget(
          new QLabel(QString::fromUtf8("PDOSは出力ファイルを選択して表示します"
                                       "。積分列は初期表示では非表示です。")));
    return page;
  };
  views_->addTab(plotPage(bandView_, bandLegend_, false),
                 QString::fromUtf8("バンド分散"));
  views_->addTab(plotPage(dosView_, dosLegend_, true), "DOS / PDOS");
  log_ = new QPlainTextEdit;
  log_->setReadOnly(true);
  log_->setFont(QFont("Consolas", 10));
  log_->setMaximumBlockCount(30000);
  views_->addTab(log_, QString::fromUtf8("計算ログ"));
  auto *results = new QWidget;
  auto *rl = new QVBoxLayout(results);
  resultFiles_ = new QListWidget;
  rl->addWidget(resultFiles_);
  auto *folder = new QPushButton(QString::fromUtf8("フォルダーを選ぶ"));
  rl->addWidget(folder);
  connect(folder, &QPushButton::clicked, this, [this] {
    auto path = QFileDialog::getExistingDirectory(
        this, QString::fromUtf8("計算結果"), resultsDir_);
    if (!path.isEmpty())
      scanResults(path);
  });
  connect(resultFiles_, &QListWidget::itemDoubleClicked, this,
          [this](QListWidgetItem *i) {
            openResult(QDir(resultsDir_).filePath(i->text()));
          });
  views_->addTab(results, QString::fromUtf8("結果ファイル"));
  status_ = new QLabel;
  status_->setWordWrap(true);
  layout->addWidget(status_);
  setCentralWidget(central);
  structureView_->selected = [this](int i) {
    if (i < atoms_->rowCount())
      atoms_->selectRow(i);
  };
  structureView_->moved = [this](int i, Vec3 p) {
    if (updating_ || !geometryValid_)
      return;
    try {
      Document d(raw_->toPlainText().toStdString());
      auto s = d.structure();
      s.atoms.at(std::size_t(i)).position = p;
      d.set_structure(s);
      replaceText(d.text());
    } catch (const std::exception &e) {
      status_->setText(QString::fromUtf8(e.what()));
    }
  };
  connect(atoms_, &QTableWidget::currentCellChanged, this,
          [this](int row, int, int, int) { structureView_->setSelected(row); });
}
void MainWindow::editScalar(const QString &key, const QString &value) {
  try {
    Document d(raw_->toPlainText().toStdString());
    if (key.compare("scf.XcType", Qt::CaseInsensitive) == 0)
      d.set_functional(value.toStdString());
    else
      d.set(key.toStdString(), value.toStdString());
    replaceText(d.text());
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::replaceText(const std::string &text, bool fit) {
  updating_ = true;
  QTextCursor cursor(raw_->document());
  cursor.beginEditBlock();
  cursor.select(QTextCursor::Document);
  cursor.insertText(QString::fromStdString(text));
  cursor.endEditBlock();
  updating_ = false;
  modified_ = true;
  updateFromText(fit);
}
void MainWindow::updateFromText(bool fit) {
  if (updating_)
    return;
  updating_ = true;
  try {
    Document d(raw_->toPlainText().toStdString());
    const auto functional =
        canonical_functional(d.value("scf.XcType", "GGA-PBE"));
    if (!lastFunctional_.empty() && functional != lastFunctional_) {
      d.set_functional(functional);
      if (d.text() != raw_->toPlainText().toStdString()) {
        QTextCursor cursor(raw_->document());
        cursor.beginEditBlock();
        cursor.select(QTextCursor::Document);
        cursor.insertText(QString::fromStdString(d.text()));
        cursor.endEditBlock();
      }
    }
    const auto structure = d.structure();
    lastFunctional_ = functional;
    inputStructure_ = structure;
    geometryValid_ = true;
    for (auto i = fields_.begin(); i != fields_.end(); ++i) {
      const auto v = QString::fromStdString(
          d.value(i.key().toStdString(), defaults_[i.key()].toStdString()));
      QSignalBlocker blocked(i.value());
      if (auto *combo = qobject_cast<QComboBox *>(i.value()))
        combo->setCurrentText(v);
      else if (auto *check = qobject_cast<QCheckBox *>(i.value()))
        check->setChecked(on(v.toStdString()));
      else
        qobject_cast<QLineEdit *>(i.value())->setText(v);
    }
    for (auto i = blocks_.begin(); i != blocks_.end(); ++i) {
      auto rows = d.block(i.key().toStdString());
      if ((i.key() == "MD.TempControl" ||
           i.key() == "MD.CellPressureControl") &&
          !rows.empty())
        rows.erase(rows.begin());
      QStringList text;
      for (const auto &row : rows)
        text << QString::fromStdString(row);
      QSignalBlocker blocked(i.value());
      i.value()->setPlainText(text.join('\n'));
    }
    populateStructure(structure);
    if (!trajectory_ && !cube_ && !fermi_) {
      structureView_->setStructure(structure, true);
      if (fit)
        structureView_->resetView();
    }
    auto problems = d.problems();
    QStringList errors;
    for (const auto &e : problems)
      errors << QString::fromStdString(e);
    status_->setText(
        errors.isEmpty()
            ? QString::fromUtf8("入力構造: ") +
                  QString::number(structure.atoms.size()) +
                  QString::fromUtf8(
                      " 原子。設定の変更は入力テキストにも反映されます。")
            : errors.join("\n"));
  } catch (const std::exception &e) {
    geometryValid_ = false;
    structureView_->setStructure({}, false);
    status_->setText(QString::fromUtf8(e.what()));
  }
  updating_ = false;
  updateRuntimeStatus();
}
void MainWindow::populateStructure(const Structure &s) {
  QSignalBlocker a(atoms_), b(species_), c(cell_);
  species_->setRowCount(int(s.species.size()));
  for (int r = 0; r < int(s.species.size()); ++r) {
    const auto &sp = s.species[std::size_t(r)];
    const QStringList row{
        QString::fromStdString(sp.name), QString::fromStdString(sp.basis),
        QString::fromStdString(sp.potential), QString::fromStdString(sp.mass)};
    for (int j = 0; j < 4; ++j)
      species_->setItem(r, j, item(row[j]));
  }
  for (int r = 0; r < 3; ++r)
    for (int j = 0; j < 3; ++j)
      cell_->setItem(r, j,
                     item(QString::fromStdString(
                         decimal(s.cell.a[std::size_t(r)][std::size_t(j)]))));
  atoms_->setRowCount(int(s.atoms.size()));
  for (int r = 0; r < int(s.atoms.size()); ++r) {
    const auto &at = s.atoms[std::size_t(r)];
    atoms_->setItem(r, 0, item(QString::number(r + 1)));
    QStringList extra;
    for (const auto &field : at.extra)
      extra << QString::fromStdString(field);
    atoms_->item(r, 0)->setData(Qt::UserRole, extra);
    atoms_->item(r, 0)->setFlags(atoms_->item(r, 0)->flags() &
                                 ~Qt::ItemIsEditable);
    atoms_->setItem(r, 1, item(QString::fromStdString(at.species)));
    for (int j = 0; j < 3; ++j)
      atoms_->setItem(
          r, j + 2,
          item(QString::fromStdString(decimal(at.position[std::size_t(j)]))));
    for (int j = 0; j < 7; ++j)
      atoms_->setItem(
          r, j + 5,
          item(j < int(at.extra.size())
                   ? QString::fromStdString(at.extra[std::size_t(j)])
                   : "0"));
    for (int j = 0; j < 3; ++j) {
      auto *cb = item("");
      cb->setFlags((cb->flags() | Qt::ItemIsUserCheckable) &
                   ~Qt::ItemIsEditable);
      cb->setCheckState(at.fixed[std::size_t(j)] ? Qt::Checked : Qt::Unchecked);
      atoms_->setItem(r, j + 12, cb);
    }
  }
}
void MainWindow::applyStructure() {
  try {
    Document d(raw_->toPlainText().toStdString());
    auto s = d.structure();
    s.species.clear();
    for (int r = 0; r < species_->rowCount(); ++r)
      s.species.push_back({tableText(species_, r, 0).toStdString(),
                           tableText(species_, r, 1).toStdString(),
                           tableText(species_, r, 2).toStdString(),
                           tableText(species_, r, 3).toStdString()});
    for (int r = 0; r < 3; ++r)
      for (int j = 0; j < 3; ++j)
        s.cell.a[std::size_t(r)][std::size_t(j)] =
            number(tableText(cell_, r, j).toStdString());
    s.periodic = s.cell.valid();
    const bool nc =
        openmx::desktop::lower(d.value("scf.SpinPolarization", "off")) == "nc";
    s.atoms.clear();
    for (int r = 0; r < atoms_->rowCount(); ++r) {
      Atom at;
      const auto retained =
          atoms_->item(r, 0)->data(Qt::UserRole).toStringList();
      for (const auto &value : retained)
        at.extra.push_back(value.toStdString());
      at.extra.resize(std::max(at.extra.size(), std::size_t(nc ? 7 : 2)), "0");
      at.species = tableText(atoms_, r, 1).toStdString();
      at.element = element_of(at.species);
      for (int j = 0; j < 3; ++j)
        at.position[std::size_t(j)] =
            number(tableText(atoms_, r, j + 2).toStdString());
      for (int j = 0; j < (nc ? 7 : 2); ++j) {
        const auto value = tableText(atoms_, r, j + 5).toStdString();
        (void)number(value);
        at.extra[std::size_t(j)] = value;
      }
      for (int j = 0; j < 3; ++j)
        at.fixed[std::size_t(j)] =
            atoms_->item(r, j + 12)->checkState() == Qt::Checked;
      s.atoms.push_back(at);
    }
    d.set_structure(s);
    trajectory_.reset();
    cube_.reset();
    fermi_.reset();
    structureView_->clearSurface();
    replaceText(d.text(), true);
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::applyBlock(const QString &key, QPlainTextEdit *editor) {
  try {
    Document d(raw_->toPlainText().toStdString());
    auto rows = nonempty(editor->toPlainText());
    if (key == "MD.TempControl" || key == "MD.CellPressureControl")
      rows.prepend(QString::number(rows.size()));
    if (key == "Band.kpath")
      d.set("Band.Nkpath", std::to_string(rows.size()));
    if (key == "MO.kpoint")
      d.set("MO.Nkpoint", std::to_string(rows.size()));
    std::vector<std::string> data;
    for (const auto &row : rows)
      data.push_back(row.toStdString());
    d.set_block(key.toStdString(), data);
    replaceText(d.text());
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::openInput(const QString &path) {
  try {
    const auto text = readText(path);
    Document d(text.toStdString());
    (void)d.structure();
    lastFunctional_ = canonical_functional(d.value("scf.XcType", "GGA-PBE"));
    updating_ = true;
    raw_->setPlainText(text);
    updating_ = false;
    inputPath_ = path;
    trajectory_.reset();
    cube_.reset();
    fermi_.reset();
    animation_.stop();
    structureView_->clearSurface();
    updateFromText(true);
    modified_ = false;
    setWindowTitle(QFileInfo(path).fileName() + " — OpenMX Desktop");
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::saveInput(bool saveAs) {
  auto path = inputPath_;
  if (saveAs || path.isEmpty())
    path = QFileDialog::getSaveFileName(this, QString::fromUtf8("OpenMX入力"),
                                        path, "OpenMX (*.dat)");
  if (path.isEmpty())
    return;
  try {
    writeFile(path, raw_->toPlainText().toUtf8());
    inputPath_ = path;
    modified_ = false;
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::importStructure() {
  const auto path = QFileDialog::getOpenFileName(
      this, QString::fromUtf8("構造の読み込み"), {}, "Structure (*.cif *.xyz)");
  if (path.isEmpty())
    return;
  try {
    std::istringstream stream(readText(path, 64000000).toStdString());
    Structure s = path.endsWith(".cif", Qt::CaseInsensitive)
                      ? read_cif(stream)
                      : read_xyz_frame(stream).structure;
    Document d(raw_->toPlainText().toStdString());
    std::map<std::string, Species> available;
    try {
      for (const auto &sp : d.structure().species)
        available[species_element(sp)] = sp;
    } catch (...) {
    }
    std::set<std::string> used;
    for (auto &a : s.atoms) {
      if (available.contains(a.element)) {
        const auto &sp = available[a.element];
        a.species = sp.name;
        for (const auto &old : inputStructure_.atoms)
          if (old.species == sp.name) {
            a.extra = old.extra;
            break;
          }
        if (used.insert(sp.name).second)
          s.species.push_back(sp);
      }
    }
    initialize_species(s, d.value("scf.XcType", "GGA-PBE"));
    d.set_structure(s);
    trajectory_.reset();
    cube_.reset();
    fermi_.reset();
    structureView_->clearSurface();
    replaceText(d.text(), true);
    status_->setText(
        QString::fromUtf8("構造を取り込みました。PAO/VPSと各原子のup/"
                          "down電子数を確認して反映してください。"));
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::exportStructure(bool cif) {
  const auto name =
      QFileDialog::getSaveFileName(this, QString::fromUtf8("構造の書き出し"),
                                   {}, cif ? "CIF (*.cif)" : "XYZ (*.xyz)");
  if (name.isEmpty())
    return;
  try {
    std::ostringstream out;
    if (cif)
      write_cif(out, structureView_->structure());
    else {
      Frame f;
      f.structure = structureView_->structure();
      write_xyz(out, f);
    }
    writeFile(name, QByteArray::fromStdString(out.str()));
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::setPlot(PlotView *view, QListWidget *legend, PlotData data,
                         bool dos) {
  QSignalBlocker blocked(legend);
  legend->clear();
  view->setData(std::move(data));
  for (std::size_t i = 0; i < view->data().curves.size(); ++i) {
    auto *entry = new QListWidgetItem(
        QString::fromStdString(view->data().curves[i].name), legend);
    entry->setFlags(entry->flags() | Qt::ItemIsUserCheckable);
    const auto &name = view->data().curves[i].name;
    const bool visible = !dos || (!name.starts_with("integrated") &&
                                  !name.starts_with("column"));
    entry->setCheckState(visible ? Qt::Checked : Qt::Unchecked);
    view->setCurveVisible(int(i), visible);
  }
  view->fit();
}
void MainWindow::openResult(const QString &path) {
  try {
    animation_.stop();
    if (path.endsWith(".md", Qt::CaseInsensitive) ||
        path.endsWith(".xyz", Qt::CaseInsensitive)) {
      trajectory_ = std::make_unique<Trajectory>(
          std::filesystem::path(path.toStdWString()),
          runStructure_.atoms.empty() ? inputStructure_ : runStructure_);
      cube_.reset();
      fermi_.reset();
      structureView_->clearSurface();
      frames_->setRange(0, std::max(0, int(trajectory_->size()) - 1));
      frames_->setValue(frames_->maximum());
      showFrame(frames_->value());
      views_->setCurrentIndex(0);
      return;
    }
    if (path.endsWith(".Band", Qt::CaseInsensitive)) {
      std::ifstream in(std::filesystem::path(path.toStdWString()));
      setPlot(bandView_, bandLegend_, read_band(in), false);
      views_->setCurrentIndex(1);
      return;
    }
    if (path.endsWith(".cube", Qt::CaseInsensitive) ||
        path.endsWith(".cub", Qt::CaseInsensitive)) {
      std::ifstream in(std::filesystem::path(path.toStdWString()));
      auto selected = std::make_shared<Cube>(read_cube(in));
      if (selected->dataset_ids.size() > 1) {
        QStringList choices;
        for (int id : selected->dataset_ids)
          choices << QString::number(id);
        bool ok = false;
        const auto choice = QInputDialog::getItem(
            this, QString::fromUtf8("Cubeデータの選択"),
            QString::fromUtf8("表示する軌道・データセットID"), choices, 0,
            false, &ok);
        if (!ok)
          return;
        const auto index = choices.indexOf(choice);
        if (index > 0) {
          in.clear();
          in.seekg(0);
          selected = std::make_shared<Cube>(read_cube(in, std::size_t(index)));
        }
      }
      cube_ = std::move(selected);
      fermi_.reset();
      trajectory_.reset();
      structureView_->setStructure(cube_->structure, false);
      surfaceInfo_->setText(
          QFileInfo(path).fileName() +
          QString::fromUtf8("：正負のψを表示。格子座標はÅ。"));
      views_->setCurrentIndex(0);
      generateSurface();
      return;
    }
    if (path.endsWith(".frmsf", Qt::CaseInsensitive)) {
      std::ifstream in(std::filesystem::path(path.toStdWString()));
      fermi_ = std::make_shared<FermiData>(read_frmsf(in));
      cube_.reset();
      trajectory_.reset();
      surfaceBand_->setMaximum(int(fermi_->bands.size()));
      surfaceBand_->setValue(1);
      structureView_->setStructure({}, false);
      surfaceInfo_->setText(
          QFileInfo(path).fileName() +
          QString::fromUtf8("：OpenMXのHa単位を使用。逆空間はÅ⁻¹。"));
      views_->setCurrentIndex(0);
      generateSurface();
      return;
    }
    std::ifstream in(std::filesystem::path(path.toStdWString()));
    setPlot(dosView_, dosLegend_, read_dos_table(in), true);
    views_->setCurrentIndex(2);
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::generateSurface() {
  if (!cube_ && !fermi_)
    return;
  if (surfaceBusy_) {
    surfacePending_ = true;
    if (cancellation_)
      cancellation_->store(true);
    return;
  }
  surfaceBusy_ = true;
  cancellation_ = std::make_shared<std::atomic_bool>(false);
  const auto cancelled = cancellation_;
  const auto cube = cube_;
  const auto fermi = fermi_;
  const auto band = surfaceBand_->value() - 1;
  const double level = iso_->value(), shift = fermiShift_->value() / hartree_ev;
  const bool bz = firstBz_->isChecked();
  surfaceInfo_->setText(QString::fromUtf8("等値面を計算中…"));
  struct Result {
    std::vector<Triangle> mesh;
    QString error;
  };
  auto *watcher = new QFutureWatcher<Result>(this);
  connect(watcher, &QFutureWatcher<Result>::finished, this,
          [this, watcher, cube, fermi] {
            const auto r = watcher->result();
            surfaceBusy_ = false;
            watcher->deleteLater();
            if (surfacePending_) {
              surfacePending_ = false;
              generateSurface();
              return;
            }
            if (cube_ != cube || fermi_ != fermi)
              return;
            if (r.error.isEmpty()) {
              structureView_->setSurface(r.mesh);
              surfaceInfo_->setText(
                  QString::fromUtf8("等値面: ") +
                  QString::number(r.mesh.size()) +
                  QString::fromUtf8(
                      " 三角形。MOは赤/青が正/負、FSは射影重みで着色。"));
            } else
              surfaceInfo_->setText(r.error);
          });
  watcher->setFuture(
      QtConcurrent::run([cube, fermi, band, level, shift, bz, cancelled] {
        Result r;
        try {
          auto cancel = [cancelled] { return cancelled->load(); };
          if (cube) {
            r.mesh = isosurface(cube->grid, level, 1, 2000000, cancel);
            auto minus = isosurface(cube->grid, -level, -1, 2000000, cancel);
            r.mesh.insert(r.mesh.end(), minus.begin(), minus.end());
          } else {
            r.mesh = isosurface(fermi->bands.at(std::size_t(band)), shift, 0,
                                2000000, cancel);
            if (bz && !cancel())
              r.mesh = first_brillouin_zone(r.mesh, fermi->reciprocal, 2000000,
                                            cancel);
          }
          if (cancel())
            throw std::runtime_error("Cancelled.");
        } catch (const std::exception &e) {
          r.error = QString::fromUtf8(e.what());
        }
        return r;
      }));
}
void MainWindow::showFrame(int frame) {
  if (!trajectory_ || frame < 0 || std::size_t(frame) >= trajectory_->size())
    return;
  try {
    const auto f = trajectory_->frame(std::size_t(frame));
    structureView_->setStructure(f.structure, false);
    frameInfo_->setText(
        QString::fromUtf8("ステップ ") + QString::number(frame + 1) + " / " +
        QString::number(trajectory_->size()) +
        "   t=" + QString::number(f.time_fs, 'g', 8) +
        " fs   E=" + QString::number(f.energy_ha, 'g', 12) +
        " Ha" + (std::isfinite(f.temperature_k) ? "   T=" + QString::number(f.temperature_k, 'g', 7) + " K" : QString()) + "   " +
        (f.scf_converged ? QString::fromUtf8("SCF収束")
                         : QString::fromUtf8("SCF収束未確認")));
    if (frame == 0)
      structureView_->resetView();
  } catch (const std::exception &e) {
    status_->setText(QString::fromUtf8(e.what()));
  }
}
void MainWindow::refreshTrajectory() {
  const auto file = runner_.directory() + "/" + runner_.systemName() + ".md";
  if (runner_.directory().isEmpty() || !QFileInfo::exists(file))
    return;
  try {
    if (!trajectory_)
      trajectory_ = std::make_unique<Trajectory>(
          std::filesystem::path(file.toStdWString()), runStructure_);
    else
      trajectory_->refresh();
    frames_->setRange(0, std::max(0, int(trajectory_->size()) - 1));
    if (follow_->isChecked())
      frames_->setValue(frames_->maximum());
    showFrame(frames_->value());
  } catch (const std::exception &e) {
    status_->setText(QString::fromUtf8(e.what()));
  }
}
void MainWindow::scanResults(const QString &dir) {
  resultsDir_ = dir;
  resultFiles_->clear();
  const auto files =
      QDir(dir).entryList({"*.Band", "*.md", "*.xyz", "*.frmsf", "*.cube",
                           "*.cub", "*.DOS.*", "*.PDOS.*"},
                          QDir::Files, QDir::Name);
  resultFiles_->addItems(files);
}
void MainWindow::updateRuntimeStatus() {
  if (!runtime_)
    return;
  const Document doc(raw_ ? raw_->toPlainText().toStdString() : std::string{});
  const auto problem = runner_.runtimeProblem(backend_->currentIndex() == 1, ranks_->value(), &doc,
                                              devices_->text().count(',') + 1);
  runtime_->setText(
      problem.isEmpty()
          ? (backend_->currentIndex() ? QString::fromUtf8("同梱CUDAエンジンで計算できます。")
                                      : QString::fromUtf8("同梱CPUエンジンで計算できます（MS-MPI・ScaLAPACK）。"))
          : problem);
  run_->setEnabled(problem.isEmpty() && geometryValid_ && !runner_.running() &&
                   !postProcess_);
  devices_->setEnabled(backend_->currentIndex() == 1);
}
void MainWindow::run() {
  try {
    Document d(raw_->toPlainText().toStdString());
    const auto problems = d.problems();
    if (!problems.empty()) {
      QStringList p;
      for (const auto &s : problems)
        p << QString::fromStdString(s);
      showError(p.join('\n'));
      return;
    }
    auto root = QFileDialog::getExistingDirectory(
        this, QString::fromUtf8("計算結果の保存先"),
        QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation));
    if (root.isEmpty())
      return;
    RunOptions options;
    options.cuda = backend_->currentIndex() == 1;
    options.ranks = ranks_->value();
    options.threads = threads_->value();
    options.devices = devices_->text();
    options.outputRoot = root;
    startCalculation(d, options);
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::startCalculation(const Document &d, const RunOptions &options) {
  runStructure_ = d.structure();
  trajectory_.reset();
  cube_.reset();
  fermi_.reset();
  structureView_->clearSurface();
  structureView_->setStructure(runStructure_, false);
  runner_.start(d, options);
  stop_->setEnabled(true);
  updateRuntimeStatus();
  poll_.start();
  views_->setCurrentIndex(3);
}
bool MainWindow::verifyCalculation(const QString &input, const QString &outputRoot, int ranks, const QString &devices) {
  openInput(input);
  if (!geometryValid_ || runner_.running() || ranks < 1) return false;
  backend_->setCurrentIndex(devices.isEmpty()?0:1);
  if (!devices.isEmpty()) devices_->setText(devices);
  ranks_->setValue(ranks);
  threads_->setValue(2);
  updateRuntimeStatus();
  if (!run_->isEnabled()) return false;
  Document d(raw_->toPlainText().toStdString());
  QEventLoop wait;
  QTimer timeout;
  timeout.setSingleShot(true);
  bool success = false;
  auto previous = runner_.finished;
  runner_.finished = [&](int code, bool stopped, bool complete) {
    previous(code, stopped, complete);
    if (complete && !stopped && trajectory_ && trajectory_->size() > 0 &&
        frames_->value() == int(trajectory_->size()) - 1) {
      const auto last = trajectory_->frame(trajectory_->size() - 1);
      const auto &shown = structureView_->structure();
      success = last.scf_converged && std::isfinite(last.energy_ha) &&
                shown.atoms.size() == last.structure.atoms.size() && !shown.atoms.empty();
      for (std::size_t i = 0; success && i < shown.atoms.size(); ++i)
        success = norm(shown.atoms[i].position - last.structure.atoms[i].position) < 1e-9;
      if (success && trajectory_->size() > 1) {
        frames_->setValue(0);
        success = frames_->value() == 0 && frameInfo_->text().contains("1 / ");
        frames_->setValue(frames_->maximum());
      }
    }
    wait.quit();
  };
  connect(&timeout, &QTimer::timeout, &wait, [&] { runner_.stop(); wait.quit(); });
  try {
    RunOptions options;
    options.cuda = !devices.isEmpty(); options.devices = devices.isEmpty()?QStringLiteral("0"):devices;
    options.ranks = ranks; options.threads = 2; options.outputRoot = outputRoot;
    startCalculation(d, options);
    timeout.start(480000);
    wait.exec();
  } catch (const std::exception &e) {
    appendLog(QString::fromUtf8(e.what()));
  }
  runner_.finished = previous;
  return success;
}
void MainWindow::generateDos(const QString &supplied) {
  if (runner_.running() || postProcess_) {
    showError(QString::fromUtf8("計算またはDOS後処理が実行中です。"));
    return;
  }
  QString metadata = supplied;
  if (metadata.isEmpty())
    metadata = QFileDialog::getOpenFileName(
        this, QString::fromUtf8("OpenMXのDOSデータ"), resultsDir_,
        "OpenMX DOS (*.Dos.val)");
  if (metadata.isEmpty())
    return;
  try {
    const QString vector =
        metadata.left(metadata.size() - QString(".val").size()) + ".vec";
    if (!QFileInfo::exists(vector))
      throw std::runtime_error("The matching .Dos.vec file is missing.");
    QFile header(metadata);
    if (!header.open(QIODevice::ReadOnly))
      throw std::runtime_error("Cannot open DOS metadata.");
    const Document data(QString::fromUtf8(header.read(262144)).toStdString());
    const auto mode = number(data.value("mode", "1"));
    const auto atom_count = number(data.value("atomnum", "0"));
    if (atom_count < 1 || atom_count > 1000000 ||
        atom_count != std::floor(atom_count))
      throw std::runtime_error("Invalid atom count in DOS metadata.");
    const int atoms = int(atom_count);
    const auto mesh = tokens(data.value("Kgrid", "1 1 1"));
    if (mesh.size() != 3)
      throw std::runtime_error("Invalid DOS k mesh.");
    bool gamma = true;
    for (const auto &n : mesh)
      gamma = gamma && number(n) == 1;
    QString prefix;
    if (mode != 5 && mode != 6 && mode != 7 && !gamma)
      prefix = "2\n";
    if (mode != 6 && mode != 7)
      prefix += QString::number(dosWidth_->value(), 'g', 12) + "\n";
    auto scripts = std::make_shared<QStringList>();
    scripts->append(prefix + "1\n");
    std::set<int> selected;
    const auto chosen = tokens(pdosAtoms_->text().toStdString());
    if (chosen.empty())
      for (int i = 1; i <= atoms; ++i)
        selected.insert(i);
    else
      for (const auto &text : chosen) {
        double n = number(text);
        if (n < 1 || n > atoms || n != std::floor(n))
          throw std::runtime_error(
              "PDOS atom number is outside the structure.");
        selected.insert(int(n));
      }
    if (atoms == 1)
      scripts->append(prefix + "2\n");
    else {
      QString batch;
      for (int atom : selected) {
        const auto word = QString::number(atom) + " ";
        if (batch.size() + word.size() > 900) {
          scripts->append(prefix + "2\n" + batch + "\n");
          batch.clear();
        }
        batch += word;
      }
      if (!batch.isEmpty())
        scripts->append(prefix + "2\n" + batch + "\n");
    }
    const auto directory =
        QFileInfo(metadata).absolutePath() + "/dos-" +
        QDateTime::currentDateTime().toString("yyyyMMdd-HHmmss") + "-" +
        QUuid::createUuid().toString(QUuid::Id128).left(8);
    if (!QDir().mkpath(directory) ||
        !QFile::copy(metadata, directory + "/results.Dos.val") ||
        !QFile::copy(vector, directory + "/results.Dos.vec"))
      throw std::runtime_error("Cannot stage DOS data; check free disk space.");
    const auto executable =
        QCoreApplication::applicationDirPath() + "/runtime/tools/OpenMXDos.exe";
    if (!QFileInfo::exists(executable))
      throw std::runtime_error("The bundled OpenMXDos.exe is missing.");
    writeFile(directory + "/postprocess.txt",
              ("source=" + metadata + "\nGaussian_width_eV=" +
               QString::number(dosWidth_->value(), 'g', 12) +
               "\nPDOS_atoms=" + pdosAtoms_->text() + "\n")
                  .toUtf8());
    auto *process = new QProcess(this);
    postProcess_ = process;
    process->setProgram(executable);
    process->setArguments({"results.Dos.val", "results.Dos.vec"});
    process->setWorkingDirectory(directory);
    process->setProcessChannelMode(QProcess::MergedChannels);
    auto index = std::make_shared<int>(0);
    connect(process, &QProcess::started, this, [process, scripts, index] {
      process->write(scripts->at(*index).toUtf8());
      process->closeWriteChannel();
    });
    connect(process, &QProcess::readyReadStandardOutput, this, [this, process] {
      appendLog(QString::fromUtf8(process->readAllStandardOutput()));
    });
    connect(process, &QProcess::errorOccurred, this,
            [this, process](QProcess::ProcessError error) {
              if (error == QProcess::FailedToStart) {
                showError(process->errorString());
                postProcess_.clear();
                stop_->setEnabled(false);
                process->deleteLater();
                updateRuntimeStatus();
              }
            });
    connect(process, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
            this,
            [this, process, scripts, index,
             directory](int code, QProcess::ExitStatus status) {
              if (code == 0 && status == QProcess::NormalExit &&
                  ++*index < scripts->size()) {
                process->start();
                return;
              }
              postProcess_.clear();
              stop_->setEnabled(false);
              updateRuntimeStatus();
              scanResults(directory);
              process->deleteLater();
              if (code != 0 || status != QProcess::NormalExit) {
                status_->setText(QString::fromUtf8(
                    "DOS後処理を終了しました。ログと出力を確認してください。"));
                return;
              }
              const auto files =
                  QDir(directory).entryList({"*.DOS.*"}, QDir::Files);
              if (files.isEmpty()) {
                showError(QString::fromUtf8(
                    "DOS出力が生成されませんでした。ログを確認してください。"));
                return;
              }
              openResult(QDir(directory).filePath(files.first()));
              status_->setText(
                  QString::fromUtf8("DOS・原子/軌道別PDOSを生成しました: ") +
                  directory);
            });
    stop_->setEnabled(true);
    run_->setEnabled(false);
    views_->setCurrentIndex(3);
    process->start();
  } catch (const std::exception &error) {
    showError(QString::fromUtf8(error.what()));
  }
}

void MainWindow::closeEvent(QCloseEvent *e) {
  if (runner_.running() ||
      (postProcess_ && postProcess_->state() != QProcess::NotRunning)) {
    const auto answer = QMessageBox::question(
        this, QString::fromUtf8("計算を停止"),
        QString::fromUtf8("計算を停止して終了しますか？"));
    if (answer != QMessageBox::Yes) {
      e->ignore();
      return;
    }
    runner_.stop();
    if (postProcess_)
      postProcess_->kill();
  }
  if (modified_) {
    const auto answer = QMessageBox::question(
        this, QString::fromUtf8("入力を保存"),
        QString::fromUtf8("変更した入力を保存しますか？"),
        QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel);
    if (answer == QMessageBox::Cancel) {
      e->ignore();
      return;
    }
    if (answer == QMessageBox::Save) {
      saveInput();
      if (modified_) {
        e->ignore();
        return;
      }
    }
  }
  e->accept();
}
bool MainWindow::smokeTest() {
  try {
    const auto path =
        QCoreApplication::applicationDirPath() + "/examples/Methane.dat";
    if (!QFileInfo::exists(path))
      return false;
    openInput(path);
    if (!geometryValid_ || inputStructure_.atoms.size() != 5)
      return false;
    for (const auto &species : inputStructure_.species) {
      const auto *standard = standard_basis(species.potential);
      if (!standard || species.basis != standard->basis)
        return false;
    }
    // Exercise the same path used by the functional selector. Check both
    // representations so a stale species table cannot hide a correct buffer.
    for (const auto &xc :
         {"LDA", "LSDA-CA", "LSDA-PW", "GGA-PBE", "PBE0", "HSE06", "GGA-PBE"}) {
      editScalar("scf.XcType", xc);
      const auto state =
          Document(raw_->toPlainText().toStdString()).structure();
      for (std::size_t i = 0; i < state.species.size(); ++i) {
        const auto expected =
            potential_for_functional(state.species[i].potential, xc);
        if (!expected || *expected != state.species[i].potential ||
            tableText(species_, int(i), 2).toStdString() != *expected)
          return false;
      }
    }
    // Raw-editor changes use the same family conversion after parsing.
    Document changed(raw_->toPlainText().toStdString());
    changed.set("scf.XcType", "LSDA-CA");
    raw_->setPlainText(QString::fromStdString(changed.text()));
    parseDelay_.stop();
    updateFromText();
    if (Document(raw_->toPlainText().toStdString())
            .structure()
            .species[0]
            .potential != "H_CA19")
      return false;
    editScalar("scf.XcType", "GGA-PBE");
    resize(1450, 900);
    show();
    QCoreApplication::processEvents();
    const auto screenshot =
        QCoreApplication::applicationDirPath() + "/desktop-smoke.png";
    return grab().save(screenshot);
  } catch (...) {
    return false;
  }
}
