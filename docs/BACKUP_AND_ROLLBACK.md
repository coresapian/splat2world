# Backup and rollback

## What to back up

- The repository itself: a full clone with all refs is the backup.
- Run outputs that must survive: the run folder for each published
  scene, including its validation report and published record.
- Server configuration: the nginx site file under
  `world-explorer/deploy/` and any environment files that set
  allowed roots, tokens or storage paths. Store secrets in a
  password manager, never in the repository.

## Backup procedure

1. Confirm the working tree is clean and the current commit is
   pushed to the remote.
2. Copy the run folders and configuration listed above to separate
   storage, then list the copy to confirm the files arrived.
3. Record the commit, the date and the test result beside the copy.

## Rollback procedure

1. Check out the last known good commit on a branch.
2. Run the full test suite on that commit.
3. If the suite passes, merge the branch to the main branch and
   delete the branch.
4. For a deployed viewer, restore the previous build output and
   the saved nginx file, reload nginx, and confirm the health
   endpoint and one scene load.
5. For stored server data created by the live tracking server,
   restore the saved runs folder; data older than the configured
   retention window is deleted by the server and is not recoverable
   unless it was copied in step 2 of the backup procedure.
