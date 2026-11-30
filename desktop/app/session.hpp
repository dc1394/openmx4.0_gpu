// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <QJsonObject>
#include <QString>
#include <openmx/desktop/document.hpp>

struct SavedCalculation {
  QString directory, system, id, source, checkpoint;
  QJsonObject run, result;
  bool restartable = false;
};

SavedCalculation readCalculation(const QString &directory);
// Validate against the editable input and stage private copies of native restart files.
int prepareContinuation(const SavedCalculation &saved, openmx::desktop::Document &deck,
                        const QString &work);
// Attach only the preceding committed frames. A replayed boundary occurs once.
void joinTrajectory(const QString &directory, const QString &work, const QString &system,
                    bool npt, int prefixFrames);
