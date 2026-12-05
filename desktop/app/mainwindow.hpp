// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "runner.hpp"
#include "view.hpp"
#include <QMainWindow>
#include <QLockFile>
#include <QMap>
#include <QPointer>
#include <QTimer>
#include <atomic>
#include <memory>
#include <openmx/desktop/formats.hpp>

class QAction;
class QDialog;
class QCheckBox;
class QComboBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QPlainTextEdit;
class QPushButton;
class QSlider;
class QSpinBox;
class QDoubleSpinBox;
class QTableWidget;
class QTabWidget;
class QFormLayout;
class QGroupBox;
class MainWindow : public QMainWindow {
public:
  explicit MainWindow(QWidget *parent = nullptr);
  ~MainWindow() override;
  void openInput(const QString &path);
  bool newCifInput(const QString &path, const QString &saveTo = {}, bool primitive = false, bool fractional = true);
  bool smokeTest();
  bool verifyCalculation(const QString &input, const QString &outputRoot, int ranks, const QString &devices = {});

protected:
  void closeEvent(QCloseEvent *) override;

private:
  void buildUi();
  void updateFromText(bool fit = false);
  void replaceText(const std::string &text, bool fit = false);
  void editBandPath();
  void clearBandResult();
  void loadBand(const QString &path, bool explicitFile);
  void refreshBandPlot();
  void updateInputBand(const openmx::desktop::Document &doc, const openmx::desktop::Cell &cell);
  void editScalar(const QString &key, const QString &value);
  void applyStructure();
  void populateStructure(const openmx::desktop::Structure &structure);
  void importStructure();
  void saveInput(bool saveAs = false);
  void exportStructure(bool cif);
  void showError(const QString &error);
  void openResult(const QString &path);
  void setPlot(PlotView *view, QListWidget *legend,
               openmx::desktop::PlotData data, bool dos);
  struct SurfacePane {
    StructureView *view = nullptr;
    QLabel *info = nullptr;
    std::shared_ptr<std::atomic_bool> task;
  };
  void generateSurface(bool orbital);
  void clearFermiView(bool clearChoices = true);
  void loadFermi(const QString &path);
  void loadCube(const QString &path, int dataset = 0, bool chooseDataset = true);
  void clearOrbitalView(bool clearChoices = false);
  void selectOrbital(const QString &path);
  void populateOrbitals(const QStringList &files, const QString &system);

  void loadTrajectory(const QString &path);
  quint64 trajectoryRequest_ = 0;
  bool loadingTrajectory_ = false;
  void displayFrame(const openmx::desktop::Frame &data, int index);
  void showFrame(int frame);
  void scanResults(const QString &directory, const QString &system = {});
  bool restoreCalculation(const QString &directory);
  void openResultsDirectory(const QString &directory);
  void rememberCalculation(const QString &directory);
  void run(bool resume = false);
  bool chooseOutputDirectory();
  void lockOutputDirectory(const QString &directory);
  void startCalculation(const openmx::desktop::Document &doc, const RunOptions &options);
  void generateDos(const QString &metadata = {});
  void updateRuntimeStatus();
  void applyBlock(const QString &key, QPlainTextEdit *editor);
  QLineEdit *addText(QFormLayout *, const QString &key, const QString &label,
                     const QString &fallback);
  QComboBox *addChoice(QFormLayout *, const QString &key, const QString &label,
                       const QStringList &choices, const QString &fallback);
  QCheckBox *addCheck(QFormLayout *, const QString &key, const QString &label);
  QWidget *blockEditor(const QString &key, const QString &label);
  void appendLog(const QString &text);
  void showConsole();
  void updateSolverChoices();
  QString inputPath_, suggestedPath_, resultsDir_, outputDirectory_;
  std::unique_ptr<QLockFile> outputLock_;
  QString sessionDir_, sessionId_;
  int savedSteps_ = 0;
  bool canResume_ = false;
  bool runWantsOrbitals_ = false;
  std::string lastFunctional_;
  QMap<QString, QWidget *> fields_;
  QMap<QString, QString> defaults_;
  QMap<QString, QPlainTextEdit *> blocks_;
  QPlainTextEdit *raw_ = nullptr;
  QPlainTextEdit *log_ = nullptr;
  QDialog *consoleWindow_ = nullptr;
  QPlainTextEdit *consoleView_ = nullptr;
  QLabel *consoleGpu_ = nullptr;
  bool waitingForCuda_ = false;
  QAction *consoleAction_ = nullptr;
  QTableWidget *atoms_ = nullptr;
  QTableWidget *species_ = nullptr;
  QTableWidget *cell_ = nullptr;
  QGroupBox *hybridSettings_ = nullptr;
  QTabWidget *views_ = nullptr;
  StructureView *structureView_ = nullptr;
  PlotView *bandView_ = nullptr;
  PlotView *dosView_ = nullptr;
  QListWidget *bandLegend_ = nullptr;
  QListWidget *dosLegend_ = nullptr;
  QListWidget *resultFiles_ = nullptr;
  QLabel *status_ = nullptr;
  QLabel *pathSummary_ = nullptr, *bandInfo_ = nullptr;
  QComboBox *bandSource_ = nullptr;
  openmx::desktop::BandAxis inputBand_, resultBand_;
  QString bandError_, bandReadError_, bandFile_, availableBand_;
  quint64 bandRequest_ = 0;
  bool bandLoading_ = false;
  QLabel *runtime_ = nullptr;
  QLabel *frameInfo_ = nullptr;
  QWidget *structurePage_ = nullptr, *orbitalPage_ = nullptr, *fermiPage_ = nullptr;
  QWidget *bandPage_ = nullptr, *dosPage_ = nullptr;
  SurfacePane moPane_, fsPane_;
  QComboBox *fermiChoice_ = nullptr;
  QString fermiPath_;
  quint64 fermiRequest_ = 0;
  bool fermiLoading_ = false;
  QComboBox *orbitalChoice_ = nullptr;
  QString cubePath_;
  quint64 cubeRequest_ = 0;
  bool cubeLoading_ = false;
  std::shared_ptr<std::atomic_bool> cubeReadCancel_;
  QComboBox *backend_ = nullptr;
  QSpinBox *ranks_ = nullptr;
  QSpinBox *threads_ = nullptr;
  QLineEdit *devices_ = nullptr;
  QPushButton *run_ = nullptr, *resume_ = nullptr;
  QPushButton *stop_ = nullptr;
  QSlider *frames_ = nullptr;
  QTimer animation_, parseDelay_;
  QCheckBox *follow_ = nullptr;
  QDoubleSpinBox *iso_ = nullptr;
  QDoubleSpinBox *dosWidth_ = nullptr;
  QLineEdit *pdosAtoms_ = nullptr;
  QPointer<QProcess> postProcess_;
  QDoubleSpinBox *fermiShift_ = nullptr;
  QSpinBox *surfaceBand_ = nullptr;
  QCheckBox *firstBz_ = nullptr;
  CalculationController runner_;
  openmx::desktop::Structure inputStructure_, runStructure_;
  TrajectorySnapshot trajectory_;
  FrameSnapshot latestFrame_;
  std::shared_ptr<openmx::desktop::Cube> cube_;
  std::shared_ptr<openmx::desktop::FermiData> fermi_;
  bool updating_ = false, modified_ = false, geometryValid_ = false;
};
