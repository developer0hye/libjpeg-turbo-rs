"""Why a directory cannot hold the issue loop's private files, if it cannot.

Usage: issue_loop_private_dir.py owner|private|tree <directory>

Prints the reason, or nothing if the directory is fit; exits 0 either way
(anything that cannot be inspected is a reason, never a pass).

- owner:   a real directory (lstat, not a symlink) owned by this user.
- private: also writable by nobody else, and carrying no ACL, which can grant
           access the mode bits do not show.
- tree:    also no directory above it is owned by anyone but this user or
           root, writable by anyone but its owner (a sticky one, like /tmp,
           aside), or carrying an ACL entry that allows anything (macOS gives
           home folders deny-only entries). The walk follows the physical
           path above the directory (symlinks resolved), which is what
           another user would have to change.

ACLs are asked of the OS, not of `ls`: Apple's `ls` shows an ACL it cannot
read as none. The ACL checks (`private`, `tree`) run on macOS and Linux only;
elsewhere they refuse every directory. They trust the ACL the file system
reports: a mount that reports none is judged by its mode bits, and on Linux an
NFSv4 mount, which reports an ACL for every file, is refused.
"""

import errno
import os
import stat
import sys

ACL_TYPE_EXTENDED = 0x00000100
ACL_FIRST_ENTRY = 0
ACL_NEXT_ENTRY = -1
ACL_EXTENDED_DENY = 2


def darwin_acl_entries(path, libc=None, get_errno=None):
    """(entries, entries that allow something) of the ACL on `path`, which
    exists. Raises OSError when the ACL cannot be read. `libc` and
    `get_errno` are injectable for tests."""
    if libc is None:
        import ctypes

        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        libc.acl_get_link_np.restype = ctypes.c_void_p
        libc.acl_get_link_np.argtypes = [ctypes.c_char_p, ctypes.c_int]
        libc.acl_get_entry.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
        ]
        libc.acl_get_tag_type.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        libc.acl_free.argtypes = [ctypes.c_void_p]
        get_errno = ctypes.get_errno
        new_pointer, new_int, by_reference = ctypes.c_void_p, ctypes.c_int, ctypes.byref
    else:
        new_pointer, new_int, by_reference = libc.new_pointer, libc.new_int, libc.by_reference
    acl = libc.acl_get_link_np(os.fsencode(path), ACL_TYPE_EXTENDED)
    if not acl:
        error = get_errno()
        # The caller lstat-ed the path, so ENOENT means it has no ACL. Any
        # other error is an ACL this process cannot read, never "none".
        if error == errno.ENOENT:
            return 0, 0
        raise OSError(error, os.strerror(error))
    try:
        entries = allows = 0
        entry = new_pointer()
        which = ACL_FIRST_ENTRY
        while libc.acl_get_entry(acl, which, by_reference(entry)) == 0:
            tag = new_int()
            if libc.acl_get_tag_type(entry, by_reference(tag)) != 0:
                raise OSError(get_errno(), "acl_get_tag_type failed")
            entries += 1
            allows += tag.value != ACL_EXTENDED_DENY
            which = ACL_NEXT_ENTRY
        return entries, allows
    finally:
        libc.acl_free(acl)


def linux_acl_entries(path, getxattr=None):
    """(entries, entries that allow something) of the ACLs on `path`: one per
    POSIX access, POSIX default or NFSv4 ACL attribute present (POSIX ACLs
    have no deny entries, so each counts as allowing). Raises OSError when an
    attribute cannot be read."""
    getxattr = getxattr or os.getxattr
    entries = 0
    for name in ("system.posix_acl_access", "system.posix_acl_default", "system.nfs4_acl"):
        try:
            getxattr(path, name, follow_symlinks=False)
        except OSError as error:
            if error.errno in (errno.ENODATA, errno.ENOTSUP, errno.EOPNOTSUPP):
                continue
            raise
        entries += 1
    return entries, entries


def platform_acl_entries(path):
    if sys.platform == "darwin":
        return darwin_acl_entries(path)
    if sys.platform.startswith("linux"):
        return linux_acl_entries(path)
    raise OSError(errno.ENOSYS, f"no ACL check for {sys.platform}")


def problem(kind, target, acl_entries=platform_acl_entries):
    try:
        info = os.lstat(target)
    except OSError as error:
        return f"cannot be inspected ({error.strerror})"
    if stat.S_ISLNK(info.st_mode):
        return "is a symlink"
    if not stat.S_ISDIR(info.st_mode):
        return "is not a directory"
    if info.st_uid != os.getuid():
        return "is not owned by you"
    if kind == "owner":
        return None
    if info.st_mode & 0o022:
        return "is writable by other users"
    try:
        if acl_entries(target)[0]:
            return "has an ACL, which can grant other users access"
    except OSError as error:
        return f"cannot be inspected (its ACL: {error.strerror})"
    if kind != "tree":
        return None
    # The directories that hold it, symlinks resolved: a symlinked ancestor
    # judged as the link would hide the directory it points to.
    path = os.path.realpath(os.path.dirname(os.path.abspath(target)))
    while True:
        try:
            above = os.lstat(path)
            grants = acl_entries(path)[1]
        except OSError as error:
            return f"is under {path}, which cannot be inspected ({error.strerror})"
        if above.st_uid not in (0, os.getuid()):
            return f"is under {path}, which another user owns"
        if above.st_mode & 0o022 and not above.st_mode & stat.S_ISVTX:
            return f"is under {path}, which other users can write"
        if grants:
            return f"is under {path}, whose ACL can grant other users access"
        parent = os.path.dirname(path)
        if parent == path:
            return None
        path = parent


def main(argv):
    if len(argv) != 3 or argv[1] not in ("owner", "private", "tree"):
        print("cannot be inspected (bad arguments to issue_loop_private_dir.py)", end="")
        return 0
    try:
        print(problem(argv[1], argv[2]) or "", end="")
    except Exception as error:  # ctypes and the like: refuse, never pass
        print(f"cannot be inspected ({error})", end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
