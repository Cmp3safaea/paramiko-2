# Copyright (C) 2003-2007  Robey Pointer <robeypointer@gmail.com>
#
# This file is part of paramiko.
#
# Paramiko is free software; you can redistribute it and/or modify it under the
# terms of the GNU Lesser General Public License as published by the Free
# Software Foundation; either version 2.1 of the License, or (at your option)
# any later version.
#
# Paramiko is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with Paramiko; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301 USA.

"""
Compression implementations for a Transport.
"""

import zlib

from paramiko.ssh_exception import SSHException

# Largest payload a single compressed packet may expand to. Matches the
# OpenSSH packet ceiling and stays well above RFC 4253's 32768-byte minimum.
MAX_DECOMPRESSED_SIZE = 256 * 1024


class ZlibCompressor:
    def __init__(self):
        # Use the default level of zlib compression
        self.z = zlib.compressobj()

    def __call__(self, data):
        return self.z.compress(data) + self.z.flush(zlib.Z_FULL_FLUSH)


class ZlibDecompressor:
    def __init__(self, max_size=MAX_DECOMPRESSED_SIZE):
        self.z = zlib.decompressobj()
        self.max_size = max_size

    def __call__(self, data):
        # Asking for one byte past the cap means a result within the cap left
        # zlib's output buffer unfilled, so no further output is pending.
        out = self.z.decompress(data, self.max_size + 1)
        if len(out) > self.max_size:
            raise SSHException(
                "Decompressed packet exceeds {} bytes".format(self.max_size)
            )
        return out
