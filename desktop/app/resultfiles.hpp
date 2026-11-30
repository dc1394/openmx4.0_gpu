// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <QString>

// Called with the destination's calculation lock held. Publish the new files
// together and retire files listed in the previous desktop output inventory.
void publishResultFiles(const QString &work, const QString &destination, bool dos = false);
